"""REST API v1 뷰 (Figma 12_API명세서_전체판 v1.1 — 26개 엔드포인트 + 검사 사진 I-07 + 토큰 재발급, JWT 인증). 카메라 촬영은 api_captures.py."""

import logging
import math
import re
import time
import uuid
from datetime import date
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.models import update_last_login
from django.db.models import Exists, OuterRef, Prefetch
from django.db.models.functions import Coalesce
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.db import transaction
from django.utils import timezone
from rest_framework import status
from rest_framework.exceptions import AuthenticationFailed, Throttled
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import TokenError
from rest_framework_simplejwt.serializers import TokenRefreshSerializer
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.views import TokenRefreshView

from . import recovery
from .authentication import revoke_refresh_tokens
from .models import (
    DetectionResult,
    Device,
    HandoverNote,
    InferenceEvent,
    InspectionJob,
    User,
)
from .experiment import ExperimentOptionError, read_experiment_options
from .pagination import StandardPagination
from .permissions import (
    IsAdminStaff,
    accessible_device_ids,
    error_response,
    has_device_access,
    not_assigned_response,
)
from .serializers import (
    DeviceSerializer,
    EventReviewSerializer,
    HandoverNoteSerializer,
    HandoverNoteWriteSerializer,
    InferenceEventSerializer,
    InspectionCreateSerializer,
    InspectionJobSerializer,
    LoginSerializer,
    NGActionSerializer,
    PasswordResetSerializer,
    SignupSerializer,
    UserMeSerializer,
)
from .pipeline_log import log_event, ms_since
from .services import (
    build_handover_report,
    execute_inspection,
    make_small_image,
    read_inspection_image,
    save_inspection_image,
)
from .shifts import TEST_DEVICE_PREFIX, day_range, filter_by_shift, shift_of
from .tasks import enqueue_inspection_job

logger = logging.getLogger("kimchi.views")

MAX_INSPECTION_IMAGE_BYTES = 20 * 1024 * 1024
# 검출 결과를 요청 본문으로 직접 넣는 필드 (테스트·시뮬레이터 전용 — 운영에서는 거부)
MANUAL_INPUT_FIELDS = ("detections", "details", "ai_http_ms", "simulate_error")
# I-07 이 사진으로 내려주는 형식. 저장 파일의 확장자는 사용자 파일명에서 오므로, 여기 없는 확장자(.html · .svg 등)는
# 브라우저가 문서로 실행하지 않게 일반 파일(application/octet-stream)로 보낸다.
IMAGE_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def events_for_response():
    """InferenceEventSerializer 가 쓰는 연관 데이터까지 쿼리 2번으로 읽는다 (결과 1번 · 검출과 클래스 1번)."""
    return InferenceEvent.objects.select_related(
        "job__device", "ai_model", "decision_rule", "reviewed_by", "action_by"
    ).prefetch_related(Prefetch("detections", queryset=DetectionResult.objects.select_related("detection_class")))


def _parse_iso_date(value):
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


# ── 03. 인증 (A-01 · A-02 · A-05 ~ A-08) ──────────────────────
class LimitedView(APIView):
    """같은 IP 의 시도 횟수를 settings 의 throttle_scope 비율로 막는다 (비밀번호 · 복구 코드 무작위 대입 방지)."""

    throttle_classes = [ScopedRateThrottle]
    throttled_message, throttled_code = "", ""

    def throttled(self, request, wait):
        seconds = math.ceil(wait or 60)
        exc = Throttled(detail=f"{self.throttled_message}, {seconds}초 뒤 다시 시도", code=self.throttled_code)
        exc.wait = seconds   # Retry-After 헤더
        raise exc


class SignupView(APIView):
    # 로그인 전 화면에서 부르므로 토큰을 보지 않는다 (만료된 토큰이 남아 있어도 401 로 막히지 않게)
    authentication_classes = []
    permission_classes = [AllowAny]

    def post(self, request):
        serializer = SignupSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        return Response(
            {
                "id": user.id,
                "username": user.username,
                "approval_status": user.approval_status,
                "recovery_code": user.new_recovery_code,   # 지금 한 번만 보여 준다 (DB 에는 해시만 남는다)
            },
            status=status.HTTP_201_CREATED,
        )


class LoginView(LimitedView):
    """A-02 로그인 — 승인 상태를 확인한 뒤 JWT(Access · Refresh)를 발급한다.

    Simple JWT 의 TokenObtainPairView 는 비밀번호와 is_active 만 보므로, 승인 대기(PENDING) ·
    반려(REJECTED) 를 구분해 알려 주는 기존 검사를 유지하려고 RefreshToken.for_user() 로 직접 발급한다.
    세션은 만들지 않는다 — 화면도 이 토큰으로 접근을 확인한다 (api.js).
    같은 IP 의 로그인 시도는 settings 'login' 비율(기본 1분 10번)을 넘으면 429 로 막는다.
    """

    authentication_classes = []
    permission_classes = [AllowAny]
    throttle_scope = "login"
    throttled_message, throttled_code = "로그인 시도 초과", "LOGIN_THROTTLED"

    def post(self, request):
        serializer = LoginSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        username = serializer.validated_data["username"]
        password = serializer.validated_data["password"]

        user = User.objects.filter(username=username).first()
        if user is None or not user.check_password(password):
            return error_response(
                "INVALID_CREDENTIALS",
                "아이디 또는 비밀번호 불일치",
                status.HTTP_401_UNAUTHORIZED,
            )
        if user.approval_status == User.ApprovalStatus.PENDING:
            return error_response(
                "PENDING",
                "관리자 승인 후 로그인 가능",
                status.HTTP_403_FORBIDDEN,
            )
        if user.approval_status == User.ApprovalStatus.REJECTED:
            return error_response(
                "REJECTED",
                "반려된 가입 신청",
                status.HTTP_403_FORBIDDEN,
            )
        if not user.is_active:
            return error_response(
                "INACTIVE",
                "비활성화된 계정",
                status.HTTP_403_FORBIDDEN,
            )

        refresh = RefreshToken.for_user(user)
        # 세션 login() 이 해 주던 마지막 로그인 시각 갱신을 토큰 발급 때 직접 한다 (관리자 화면 · 계정 관리용)
        update_last_login(None, user)
        return Response(
            {"access": str(refresh.access_token), "refresh": str(refresh), "user": UserMeSerializer(user).data},
            status=status.HTTP_200_OK,
        )


class SafeTokenRefreshSerializer(TokenRefreshSerializer):
    """Simple JWT 는 토큰의 사용자가 지워졌으면 DoesNotExist(500) 를 낸다 → 401 로 바꾼다."""

    def validate(self, attrs):
        try:
            return super().validate(attrs)
        except get_user_model().DoesNotExist:
            raise AuthenticationFailed(
                self.error_messages["no_active_account"], "no_active_account"
            ) from None


class SafeTokenRefreshView(TokenRefreshView):
    """A-03 Access 재발급."""

    serializer_class = SafeTokenRefreshSerializer


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response(UserMeSerializer(request.user).data)


class LogoutView(APIView):
    """A-06 로그아웃 — 보낸 Refresh 를 Simple JWT 블랙리스트에 올려 더 이상 재발급(A-03)에 못 쓰게 한다.

    요청: {"refresh": "<JWT>"} (Authorization: Bearer <access> 필요) → 205 Reset Content.
    브라우저는 응답과 관계없이 localStorage 의 토큰을 지운다 (api.js clearTokens()).
    이미 발급된 Access 는 만료(30분)까지는 남는다 — JWT 특성이라 Access 수명을 짧게 둔다.
    """

    permission_classes = [IsAuthenticated]

    def post(self, request):
        raw = request.data.get("refresh")
        if not raw:
            return error_response("REFRESH_REQUIRED", "refresh 토큰 필요", status.HTTP_400_BAD_REQUEST)
        try:
            refresh = RefreshToken(raw)
        except TokenError:
            # 이미 만료 · 폐기됐거나 위조된 토큰 — 쓸 수 없는 토큰이므로 폐기할 것도 없다
            return error_response("INVALID_REFRESH", "유효하지 않은 refresh 토큰", status.HTTP_400_BAD_REQUEST)
        if str(refresh.get("user_id")) != str(request.user.pk):
            return error_response("NOT_YOUR_TOKEN", "본인의 refresh 토큰만 폐기 가능", status.HTTP_403_FORBIDDEN)
        refresh.blacklist()
        return Response(status=status.HTTP_205_RESET_CONTENT)


class PasswordResetView(LimitedView):
    """A-07 비밀번호 찾기 — 아이디와 복구 코드가 맞으면 새 비밀번호로 바꾼다. 로그인 없이 쓴다.

    쓴 코드는 바로 못 쓰게 되고 새 코드를 한 번 보여 준다. 예전 로그인(Refresh)도 모두 끊는다.
    승인 상태는 바꾸지 않으므로 승인 대기 · 반려된 계정은 비밀번호를 바꿔도 로그인할 수 없다.
    """

    authentication_classes = []
    permission_classes = [AllowAny]
    throttle_scope = "recovery"
    throttled_message, throttled_code = "비밀번호 찾기 시도 초과", "RECOVERY_THROTTLED"

    def post(self, request):
        serializer = PasswordResetSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        with transaction.atomic():   # 같은 코드로 동시에 두 번 바꾸지 못하게 계정을 잠근다
            user = User.objects.select_for_update().filter(username=data["username"]).first()
            if not recovery.is_valid_code(user, data["recovery_code"]):
                # 아이디가 없는지, 코드가 틀렸는지는 구분해 주지 않는다
                return error_response("INVALID_RECOVERY_CODE", "아이디 또는 복구 코드 불일치",
                                      status.HTTP_400_BAD_REQUEST)
            user.set_password(data["password"])
            code = recovery.issue_code(user)
            user.save(update_fields=["password", "recovery_code"])
            revoke_refresh_tokens([user])
        log_event(logger, "user.password_reset", user_id=user.pk)
        return Response({"recovery_code": code})


class RecoveryCodeView(LimitedView):
    """A-08 내 복구 코드 새로 만들기. 자리를 비운 사이 남이 만들지 못하게 지금 비밀번호를 다시 확인한다."""

    permission_classes = [IsAuthenticated]
    throttle_scope = "recovery"
    throttled_message, throttled_code = "비밀번호 확인 시도 초과", "RECOVERY_THROTTLED"

    def post(self, request):
        user = request.user
        if not user.check_password(str(request.data.get("password", ""))):
            return error_response("WRONG_PASSWORD", "지금 비밀번호 불일치", status.HTTP_400_BAD_REQUEST)
        code = recovery.issue_code(user)
        user.save(update_fields=["recovery_code"])
        log_event(logger, "user.recovery_code", user_id=user.pk, by=user.pk)
        return Response({"recovery_code": code})


# ── 04. 라인 · 검사 (L-01~03 · I-01~03 · I-05 · I-06) ──────────
class LineListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        allowed_ids = accessible_device_ids(request.user)
        qs = Device.objects.filter(id__in=allowed_ids).order_by("id")
        return Response(DeviceSerializer(qs, many=True).data)


class LineStartView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        device = get_object_or_404(Device, pk=pk)
        if not has_device_access(request.user, device.id):
            return not_assigned_response()
        if not device.is_active:
            return error_response(
                "LINE_DISABLED",
                "사용 중지된 라인",
                status.HTTP_403_FORBIDDEN,
            )
        if device.is_running:
            return error_response(
                "LINE_ALREADY_RUNNING",
                "이미 작동 중인 라인",
                status.HTTP_409_CONFLICT,
            )
        device.is_running = True
        device.save(update_fields=["is_running"])
        return Response(DeviceSerializer(device).data, status=status.HTTP_200_OK)


class LineStopView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        device = get_object_or_404(Device, pk=pk)
        if not has_device_access(request.user, device.id):
            return not_assigned_response()
        device.is_running = False
        device.save(update_fields=["is_running"])
        return Response(DeviceSerializer(device).data, status=status.HTTP_200_OK)


def create_inspection_job(device, user, uploaded):
    """검사 사진을 저장하고 Job(PENDING)을 만든다. 파일 업로드(I-01)와 카메라 촬영(C-04)이 같이 쓴다."""
    request_id = uuid.uuid4()   # Job 이 생기기 전 로그를 잇는 값 (Job.request_id 로 저장)
    log_event(logger, "inspection.received", request_id=request_id, user_id=user.id if user else None,
              device=device.device_id, bytes=uploaded.size, mode="async" if settings.INSPECTION_ASYNC else "sync")
    image_bytes = uploaded.read()
    input_ref = save_inspection_image(device, image_bytes, uploaded.name)
    # autocommit: create() 가 끝나면 DB 에 커밋돼 있다 → 그 뒤에 큐에 등록한다 (Worker 가 Job 을 못 찾는 일 방지)
    job = InspectionJob.objects.create(
        device=device,
        user=user,
        status=InspectionJob.Status.PENDING,
        input_ref=input_ref,
        request_id=request_id,
    )
    log_event(logger, "job.created", job_id=job.id, request_id=request_id, status=job.status)
    return job, image_bytes


class InspectionCreateView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        t0 = time.perf_counter()
        serializer = InspectionCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        v = serializer.validated_data

        device = Device.objects.filter(device_id=v["device_id"]).first()
        if device is None:
            return error_response(
                "DEVICE_NOT_FOUND",
                "존재하지 않는 장치",
                status.HTTP_404_NOT_FOUND,
            )
        if not has_device_access(request.user, device.id):
            return not_assigned_response()
        if not device.is_active:
            return error_response(
                "LINE_DISABLED",
                "사용 중지된 라인",
                status.HTTP_403_FORBIDDEN,
            )

        uploaded = request.FILES.get("file")
        manual_allowed = getattr(settings, "AI_ALLOW_MANUAL_DETECTIONS", False)

        if uploaded is not None:
            # 실제 AI 경로: 이미지 저장 → Job(PENDING) 저장 → [비동기] Redis 큐 등록 후 202 / [동기] 바로 추론 · 저장
            if uploaded.size > MAX_INSPECTION_IMAGE_BYTES:
                return error_response(
                    "IMAGE_TOO_LARGE",
                    "검사 사진은 20MB 이하만 가능",
                    status.HTTP_400_BAD_REQUEST,
                )
            try:
                experiment = read_experiment_options(request.headers)
            except ExperimentOptionError as exc:
                return error_response(exc.code, exc.message, status.HTTP_400_BAD_REQUEST)
            job, image_bytes = create_inspection_job(device, request.user, uploaded)

            if settings.INSPECTION_ASYNC:
                if not enqueue_inspection_job(job, experiment=experiment):
                    log_event(logger, "inspection.rejected", logging.ERROR, job_id=job.id, http_status=503,
                              response_ms=ms_since(t0))
                    return Response(
                        {
                            "code": "QUEUE_UNAVAILABLE",
                            "message": "검사 작업 접수 실패, 잠시 후 다시 시도",
                            "job_id": str(job.id),
                        },
                        status=status.HTTP_503_SERVICE_UNAVAILABLE,
                    )
                job.refresh_from_db(fields=["status"])
                log_event(logger, "inspection.accepted", job_id=job.id, http_status=202, status=job.status,
                          response_ms=ms_since(t0))
                return Response(
                    {
                        "job_id": str(job.id),
                        "request_id": str(job.request_id),
                        "status": job.status,
                        "status_url": f"/api/v1/jobs/{job.id}/",
                    },
                    status=status.HTTP_202_ACCEPTED,
                )

            job, event = execute_inspection(
                device=device,
                input_ref=job.input_ref,
                user=request.user,
                job=job,
                image_bytes=image_bytes,
                image_filename=uploaded.name,
                image_content_type=getattr(uploaded, "content_type", None),
                experiment=experiment,
            )
        elif manual_allowed:
            # 테스트·시뮬레이터 전용: 요청 본문의 검출 결과로 판정 (AI_ALLOW_MANUAL_DETECTIONS=True 일 때만)
            job, event = execute_inspection(
                device=device,
                input_ref=v["input_ref"],
                user=request.user,
                raw_detections=v.get("detections") or [],
                details=v.get("details"),
                ai_http_ms=v.get("ai_http_ms"),
                simulate_error=v.get("simulate_error") or None,
            )
        elif any(k in request.data for k in MANUAL_INPUT_FIELDS):
            return error_response(
                "MANUAL_INPUT_DISABLED",
                "검출 결과 직접 입력 불가, 검사 사진 필요",
                status.HTTP_400_BAD_REQUEST,
            )
        else:
            return error_response(
                "IMAGE_REQUIRED",
                "검사할 이미지 선택 필요",
                status.HTTP_400_BAD_REQUEST,
            )
        log_event(logger, "inspection.responded", job_id=job.id, http_status=201, status=job.status,
                  response_ms=ms_since(t0))
        return Response(
            {
                "job_id": str(job.id),
                "status": job.status,
                "error_message": job.error_message,
                "event": InferenceEventSerializer(event).data if event else None,
            },
            status=status.HTTP_201_CREATED,
        )


class EventListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        qs = (
            events_for_response()
            .annotate(eff_decision=Coalesce("final_decision", "decision"))
            .order_by("-captured_at", "-id")
        )
        # 관리자는 모든 라인을 보므로 라인 조건을 걸지 않는다.
        # 전체 라인 IN 조건을 걸면 DB 가 captured_at 인덱스를 못 쓰고 전체 이력을 정렬한다
        # (SQLite 10만 건 기준 이력 API 149ms → 5ms, docs/06 1-3 ⑥). 모든 Job 은 Device 가 필수라 결과는 같다.
        if not request.user.is_staff:
            qs = qs.filter(job__device_id__in=accessible_device_ids(request.user))

        line = request.query_params.get("line")
        if line:
            qs = qs.filter(job__device__line_name=line)

        # basis=dashboard: 대시보드 그래프를 눌러 온 조회. Data Mart 와 같은 기준(관리자가 바꾸기 전 AI 판정,
        # 시험용 장치 제외)으로 걸러야 그래프의 건수와 목록의 건수가 같다
        by_dashboard = request.query_params.get("basis") == "dashboard"
        if by_dashboard:
            qs = qs.exclude(job__device__device_id__startswith=TEST_DEVICE_PREFIX)

        device = request.query_params.get("device")
        if device:
            qs = qs.filter(job__device__device_id=device)

        decision = request.query_params.get("decision")
        if decision:
            qs = qs.filter(**{"decision" if by_dashboard else "eff_decision": decision})

        # 확정 이물(NG 기준 이상)로 이 클래스가 나온 검사 — 대시보드 이물 유형(D-05)과 같은 조건
        class_id = request.query_params.get("class_id")
        if class_id:
            if not re.fullmatch(r"[0-9]{1,4}", class_id):   # 너무 큰 숫자는 DB 가 받지 못한다
                qs = qs.none()
            else:
                qs = qs.filter(Exists(DetectionResult.objects.filter(
                    inference_event=OuterRef("pk"),
                    detection_class_id=int(class_id),
                    detection_class__is_defect=True,
                    detection_class__is_enabled=True,
                    confidence__gte=OuterRef("decision_rule__ng_threshold"),
                )))

        # 날짜·교대는 KST 시각 범위로 바꿔 DB 에서 거른다 (전체 이력을 Python 으로 읽지 않음)
        target_date = _parse_iso_date(request.query_params.get("date"))
        target_shift = request.query_params.get("shift") or None
        qs = filter_by_shift(qs, "captured_at", target_date, target_shift)
        date_from = _parse_iso_date(request.query_params.get("from"))
        date_to = _parse_iso_date(request.query_params.get("to"))
        if date_from:
            qs = qs.filter(captured_at__gte=day_range(date_from)[0])
        if date_to:
            qs = qs.filter(captured_at__lt=day_range(date_to)[1])

        paginator = StandardPagination()
        page = paginator.paginate_queryset(qs, request, view=self)
        return paginator.get_paginated_response(InferenceEventSerializer(page, many=True).data)


class EventDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, event_id):
        ev = get_object_or_404(events_for_response(), event_id=event_id)
        if not has_device_access(request.user, ev.job.device_id):
            return not_assigned_response()
        return Response(InferenceEventSerializer(ev).data)


class EventImageView(APIView):
    """I-07 검사 사진 — 저장해 둔 원본(media/inspect/)을 담당 라인 사용자에게만 내려준다.

    /media/ 를 그대로 열면 주소만 알아도 누구나 볼 수 있으므로, 권한을 확인하는 API 로만 제공한다.
    <img src> 는 JWT 헤더를 못 붙이므로 화면은 apiFetch(asBlob) 로 받아 캔버스에 그린다.
    ?size=small 이면 목록에 쓰는 작은 사진(JPEG)을 준다.
    """

    permission_classes = [IsAuthenticated]

    def get(self, request, event_id):
        ev = get_object_or_404(InferenceEvent.objects.select_related("job"), event_id=event_id)
        if not has_device_access(request.user, ev.job.device_id):
            return not_assigned_response()
        image_bytes = read_inspection_image(ev.job.input_ref)
        if image_bytes is None:
            return error_response(
                "IMAGE_NOT_FOUND",
                "저장된 검사 사진 없음",
                status.HTTP_404_NOT_FOUND,
            )
        if request.query_params.get("size") == "small":
            image_bytes = make_small_image(image_bytes)
            if image_bytes is None:
                return error_response(
                    "IMAGE_NOT_FOUND",
                    "작은 사진을 만들 수 없는 형식",
                    status.HTTP_404_NOT_FOUND,
                )
            content_type = "image/jpeg"
        else:
            content_type = IMAGE_CONTENT_TYPES.get(Path(ev.job.input_ref).suffix.lower(), "application/octet-stream")
        response = HttpResponse(image_bytes, content_type=content_type)
        response["X-Content-Type-Options"] = "nosniff"
        response["Cache-Control"] = "private, no-store"   # 공용 PC 에서 로그아웃 뒤에 남지 않게
        return response


class JobDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, job_id):
        job = get_object_or_404(
            InspectionJob.objects.select_related("device", "user", "event"),
            id=job_id,
        )
        if not has_device_access(request.user, job.device_id):
            return not_assigned_response()
        # 화면이 202 접수 후 이 API 로 상태를 반복 조회한다 (I-05)
        log_event(logger, "job.status.poll", job_id=job.id, status=job.status)
        return Response(InspectionJobSerializer(job).data)


class LatestJobView(APIView):
    """I-08 장치의 가장 최근 검사 1건 (신호등이 1초마다 조회). 검사한 적이 없으면 204"""

    permission_classes = [IsAuthenticated]

    def get(self, request):
        device = get_object_or_404(Device, device_id=request.query_params.get("device_id", ""))
        if not has_device_access(request.user, device.id):
            return not_assigned_response()
        job = InspectionJob.objects.filter(device=device).select_related("event").order_by("-created_at", "-id").first()
        if job is None:
            return Response(status=status.HTTP_204_NO_CONTENT)
        event = getattr(job, "event", None)
        return Response({
            "job_id": str(job.id),
            "device_id": device.device_id,
            "status": job.status,
            "decision": event.decision if event else None,
            "predicted_label": event.predicted_label if event else None,
            "error_message": job.error_message,
            "created_at": job.created_at,
        })


class EventActionView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        ev = get_object_or_404(events_for_response(), pk=pk)
        if not has_device_access(request.user, ev.job.device_id):
            return not_assigned_response()
        effective = ev.final_decision or ev.decision
        if effective != InferenceEvent.Decision.NG:
            return error_response(
                "NOT_NG_EVENT",
                "NG 판정에만 조치 기록 가능",
                status.HTTP_400_BAD_REQUEST,
            )
        serializer = NGActionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        ev.action_type = serializer.validated_data["action_type"]
        ev.action_by = request.user
        ev.action_at = timezone.now()
        ev.save(update_fields=["action_type", "action_by", "action_at"])
        return Response(InferenceEventSerializer(ev).data, status=status.HTTP_200_OK)


# ── 04-2. 판정 검토 (R-01 · R-02 · R-03, 관리자 전용) ─────────
class ReviewListView(APIView):
    permission_classes = [IsAdminStaff]

    def get(self, request):
        review_type = request.query_params.get("type", "unknown")
        paginator = StandardPagination()
        if review_type == "failed":
            # 재시도 안 한 실패 = NOT EXISTS (재시도 Job). retries__isnull 의 LEFT JOIN 은 Job 표 전체를 훑어
            # 데이터에 비례해 느려지고, NOT EXISTS 는 실패 Job 마다 retry_of 인덱스만 본다 (D-08 failures 와 같은 방식)
            qs = (
                InspectionJob.objects.select_related("device", "user", "event")   # event: 직렬화의 event_id (행마다 쿼리 방지)
                .filter(status=InspectionJob.Status.FAILED)
                .filter(~Exists(InspectionJob.objects.filter(retry_of=OuterRef("pk"))))
                .order_by("created_at", "id")
            )
            page = paginator.paginate_queryset(qs, request, view=self)
            return paginator.get_paginated_response(InspectionJobSerializer(page, many=True).data)

        qs = (
            events_for_response()
            .filter(decision=InferenceEvent.Decision.UNKNOWN, final_decision__isnull=True)
            .order_by("captured_at", "id")
        )
        page = paginator.paginate_queryset(qs, request, view=self)
        return paginator.get_paginated_response(InferenceEventSerializer(page, many=True).data)


class EventReviewView(APIView):
    permission_classes = [IsAdminStaff]

    def post(self, request, pk):
        # 있는지 · AI 판정만 확인 (응답은 저장 뒤 다시 읽음). decision 은 저장 뒤 바뀌지 않는 값이다.
        ev = get_object_or_404(InferenceEvent.objects.only("id", "decision"), pk=pk)
        # R-02 는 판정보류(UNKNOWN) 확정 전용. AI 가 OK · NG 로 판정한 결과를 API 로 바꾸면 변경 이력 없이
        # 판정이 뒤집히므로 거절한다 — AI 판정 정정은 Admin 에서 (이력이 남음).
        if ev.decision != InferenceEvent.Decision.UNKNOWN:
            return error_response(
                "NOT_UNKNOWN_EVENT",
                "판정보류(UNKNOWN)만 최종 확정 가능, 정정은 관리 화면(Admin)에서",
                status.HTTP_400_BAD_REQUEST,
            )
        serializer = EventReviewSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        # 이미 검토한 결과는 API 로 덮어쓰지 않는다 (누가 · 왜 바꿨는지 기록이 사라지므로). 정정은 Admin 에서 하고,
        # Admin 이 변경 이력을 남긴다. "아직 검토 전" 확인과 저장을 UPDATE 한 번으로 해서 두 관리자가 동시에
        # 눌러도 먼저 도착한 한 명만 저장되고 나머지는 409 를 받는다.
        saved = InferenceEvent.objects.filter(pk=ev.pk, final_decision__isnull=True).update(
            final_decision=serializer.validated_data["final_decision"],
            review_reason=serializer.validated_data["review_reason"],
            reviewed_by=request.user,
            reviewed_at=timezone.now(),
        )
        if not saved:
            return error_response(
                "ALREADY_REVIEWED",
                "이미 검토한 판정, 정정은 관리 화면(Admin)에서",
                status.HTTP_409_CONFLICT,
            )
        # refresh_from_db() 는 select_related 로 읽어 둔 연관 객체를 지워, 응답을 만들며 Job · 장치 · 모델 ·
        # 검토자 · 검출 · 클래스를 하나씩 다시 읽었다(쿼리 11개). 저장한 값과 연관 데이터를 한 번에 다시 읽는다.
        ev = events_for_response().get(pk=ev.pk)
        return Response(InferenceEventSerializer(ev).data, status=status.HTTP_200_OK)


class JobRetryView(APIView):
    permission_classes = [IsAdminStaff]

    def post(self, request, job_id):
        # 원래 Job 행을 잠그고 확인 · 생성한다. 잠그지 않으면 동시에 온 요청이 모두 "재시도 없음"으로 보고
        # 새 Job 을 여러 개 만든다. 큐 등록은 커밋한 뒤(with 블록 밖)에 한다.
        with transaction.atomic():
            job = get_object_or_404(
                InspectionJob.objects.select_related("device").select_for_update(of=("self",)), id=job_id
            )
            if job.status != InspectionJob.Status.FAILED:
                return error_response(
                    "NOT_RETRYABLE",
                    "실패(FAILED) 상태의 작업만 재시도 가능",
                    status.HTTP_400_BAD_REQUEST,
                )
            if job.retries.exists():
                # 재시도 버튼 더블클릭 등으로 같은 Job 을 두 번 재시도해 AI 호출이 중복되는 것을 막는다.
                return error_response(
                    "ALREADY_RETRIED",
                    "이미 재시도한 작업, 재시도로 만든 새 작업 확인 필요",
                    status.HTTP_409_CONFLICT,
                )
            new_job = InspectionJob.objects.create(
                device=job.device,
                user=request.user,
                task=job.task,
                status=InspectionJob.Status.PENDING,
                input_ref=job.input_ref,
                retry_of=job,
            )
        log_event(logger, "job.retry.created", job_id=new_job.id, retry_of=job.id, status=new_job.status)
        # 저장해 둔 같은 이미지(input_ref)를 다시 추론한다. 이미지가 없으면 새 Job 도 FAILED(IMAGE_NOT_FOUND).
        if settings.INSPECTION_ASYNC:
            # 검사 버튼과 같은 큐 · Task 로 실행 (Worker 가 처리)
            if not enqueue_inspection_job(new_job):
                return Response(
                    {
                        "code": "QUEUE_UNAVAILABLE",
                        "message": "재시도 작업 접수 실패, 잠시 후 다시 시도",
                        "job_id": str(new_job.id),
                    },
                    status=status.HTTP_503_SERVICE_UNAVAILABLE,
                )
            new_job.refresh_from_db()
        else:
            execute_inspection(device=job.device, input_ref=job.input_ref, user=request.user, job=new_job)
        return Response(InspectionJobSerializer(new_job).data, status=status.HTTP_202_ACCEPTED)


# ── 05. 교대 인수인계 (H-01 · H-02 · H-03) ───────────────────
class HandoverView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        today_kst, cur_shift = shift_of(timezone.now())
        target_date = _parse_iso_date(request.query_params.get("date")) or today_kst
        shift = request.query_params.get("shift") or cur_shift
        if shift not in {c[0] for c in HandoverNote.Shift.choices}:
            return error_response("INVALID_SHIFT", "올바르지 않은 교대 구분", status.HTTP_400_BAD_REQUEST)

        line_name = request.query_params.get("line")
        if not line_name:
            allowed_ids = accessible_device_ids(request.user)
            first_dev = Device.objects.filter(id__in=allowed_ids).order_by("id").first()
            if first_dev is None:
                return error_response("NOT_ASSIGNED_LINE", "담당 라인 없음", status.HTTP_403_FORBIDDEN)
            line_name = first_dev.line_name

        line_devices = list(Device.objects.filter(line_name=line_name))
        if not line_devices:
            return error_response("LINE_NOT_FOUND", "존재하지 않는 라인", status.HTTP_404_NOT_FOUND)
        if not any(has_device_access(request.user, d.id) for d in line_devices):
            return not_assigned_response()

        return Response(build_handover_report(target_date, shift, line_name))

    def post(self, request):
        serializer = HandoverNoteWriteSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        v = serializer.validated_data

        line_devices = list(Device.objects.filter(line_name=v["line"]).order_by("id"))
        if not line_devices:
            return error_response("LINE_NOT_FOUND", "존재하지 않는 라인", status.HTTP_404_NOT_FOUND)
        if not any(has_device_access(request.user, d.id) for d in line_devices):
            return not_assigned_response()

        device = line_devices[0]
        values = {"note": v["note"], "written_by": request.user, "written_at": timezone.now()}
        note_obj, created = HandoverNote.objects.get_or_create(
            date=v["date"], shift=v["shift"], device=device, defaults=values,
        )
        if not created:
            # "확인 전인지 검사 + 저장"을 UPDATE 한 번으로 한다 — 저장 직전에 관리자가 확인(H-03)해도 덮어쓰지 않는다
            saved = HandoverNote.objects.filter(pk=note_obj.pk, confirmed_at__isnull=True).update(**values)
            if not saved:
                return error_response(
                    "HANDOVER_LOCKED",
                    "관리자가 확인한 인수인계 메모는 수정 불가",
                    status.HTTP_409_CONFLICT,
                )
            note_obj = HandoverNote.objects.select_related("device", "written_by", "confirmed_by").get(pk=note_obj.pk)
        return Response(HandoverNoteSerializer(note_obj).data, status=status.HTTP_201_CREATED)


class HandoverConfirmView(APIView):
    permission_classes = [IsAdminStaff]

    def post(self, request, pk):
        note_obj = get_object_or_404(HandoverNote.objects.only("id"), pk=pk)   # 있는지만 확인 (응답은 저장 뒤 다시 읽음)
        # 확인 기록(누가 · 언제)은 한 번만 남긴다 — 검토(R-02)와 같은 방식, 정정은 Admin 에서
        saved = HandoverNote.objects.filter(pk=note_obj.pk, confirmed_at__isnull=True).update(
            confirmed_by=request.user, confirmed_at=timezone.now(),
        )
        if not saved:
            return error_response(
                "ALREADY_CONFIRMED",
                "이미 확인한 인수인계, 정정은 관리 화면(Admin)에서",
                status.HTTP_409_CONFLICT,
            )
        # refresh_from_db() 대신 장치 · 작성자 · 확인자를 한 번에 다시 읽는다 (쿼리 6 → 3)
        note_obj = HandoverNote.objects.select_related("device", "written_by", "confirmed_by").get(pk=note_obj.pk)
        return Response(HandoverNoteSerializer(note_obj).data, status=status.HTTP_200_OK)


# 06. Data Mart · 관리자 대시보드 (D-01 ~ D-08) 는 api_dashboard.py

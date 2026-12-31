"""사용자 관리 API (U-01 ~ U-04 · 관리자 전용). 화면은 SCR-07 /users/.

관리자(is_staff) 계정은 여기서 바꾸거나 지우지 않는다. 실수로 자기 자신이나 다른 관리자를 막아
아무도 못 들어오는 일을 피하고, 필요하면 Django Admin 에서 한다.
"""
import logging

from django.db import IntegrityError, transaction
from rest_framework import serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import recovery
from .authentication import approve_accounts, reject_accounts
from .models import Device, HandoverNote, User, UserLine
from .permissions import IsAdminStaff, error_response
from .pipeline_log import log_event

logger = logging.getLogger("kimchi.users")


class ManagedUserSerializer(serializers.ModelSerializer):
    line_ids = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = ("id", "username", "approval_status", "is_active", "is_staff", "line_ids", "date_joined", "last_login")

    def get_line_ids(self, obj):
        return sorted(line.device_id for line in obj.assigned_lines.all())


class UserUpdateSerializer(serializers.Serializer):
    approval_status = serializers.ChoiceField(
        choices=[User.ApprovalStatus.APPROVED, User.ApprovalStatus.REJECTED], required=False
    )
    line_ids = serializers.PrimaryKeyRelatedField(
        queryset=Device.objects.filter(is_active=True), many=True, required=False
    )

    def validate(self, attrs):
        if not attrs:
            raise serializers.ValidationError("바꿀 값 필요 (approval_status 또는 line_ids)")
        return attrs


def _locked_worker(pk):
    """바꿀 작업자 계정을 잠가서 읽는다. (계정, 오류 응답) 중 하나만 값이 있다."""
    user = User.objects.select_for_update().filter(pk=pk).first()
    if user is None:
        return None, error_response("USER_NOT_FOUND", "이미 삭제됐거나 없는 사용자", status.HTTP_404_NOT_FOUND)
    if user.is_staff:
        return None, error_response(
            "ADMIN_ACCOUNT", "관리자 계정은 이 화면에서 변경 불가", status.HTTP_403_FORBIDDEN
        )
    return user, None


class UserListView(APIView):
    """U-01 사용자 목록과 지정할 수 있는 라인."""

    permission_classes = [IsAdminStaff]

    def get(self, request):
        users = User.objects.prefetch_related("assigned_lines").order_by("-date_joined", "-id")
        lines = Device.objects.filter(is_active=True).order_by("id").values("id", "device_id", "name", "line_name")
        return Response({"lines": list(lines), "users": ManagedUserSerializer(users, many=True).data})


class UserDetailView(APIView):
    permission_classes = [IsAdminStaff]

    def patch(self, request, pk):
        """U-02 승인 · 반려와 담당 라인 지정. 보낸 값만 바꾸고, 둘 다 보내면 함께 저장한다."""
        serializer = UserUpdateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        changes = serializer.validated_data
        with transaction.atomic():
            user, error = _locked_worker(pk)
            if error:
                return error
            if "line_ids" in changes:
                chosen = changes["line_ids"]
                # 사용 중지된 라인은 화면에 없으므로 그 지정은 건드리지 않는다
                UserLine.objects.filter(user=user, device__is_active=True).exclude(device__in=chosen).delete()
                UserLine.objects.bulk_create(
                    [UserLine(user=user, device=device) for device in chosen], ignore_conflicts=True
                )
            if "approval_status" in changes:
                approved = changes["approval_status"] == User.ApprovalStatus.APPROVED
                (approve_accounts if approved else reject_accounts)([user.pk])
        log_event(logger, "user.updated", user_id=user.pk, by=request.user.pk, changed=",".join(sorted(changes)),
                  status=changes.get("approval_status"))
        return Response(ManagedUserSerializer(User.objects.prefetch_related("assigned_lines").get(pk=user.pk)).data)

    def delete(self, request, pk):
        """U-03 계정 삭제. 검사 기록은 남고 검사한 사람만 비워진다 (SET NULL)."""
        in_use = error_response(
            "HAS_HANDOVER", "인수인계를 작성한 계정은 삭제 불가, 승인 취소로 로그인 차단 가능", status.HTTP_409_CONFLICT
        )
        try:
            with transaction.atomic():
                user, error = _locked_worker(pk)
                if error:
                    return error
                if HandoverNote.objects.filter(written_by=user).exists():
                    return in_use
                user.delete()
        except IntegrityError:   # 확인한 직후 인수인계가 저장된 경우
            return in_use
        log_event(logger, "user.deleted", user_id=pk, by=request.user.pk)
        return Response(status=status.HTTP_204_NO_CONTENT)


class UserRecoveryCodeView(APIView):
    """U-04 복구 코드 발급. 코드도 비밀번호도 잊은 작업자에게 전해 주면, 새 비밀번호는 본인이 정한다."""

    permission_classes = [IsAdminStaff]

    def post(self, request, pk):
        with transaction.atomic():
            user, error = _locked_worker(pk)
            if error:
                return error
            code = recovery.issue_code(user)
            user.save(update_fields=["recovery_code"])
        log_event(logger, "user.recovery_code", user_id=user.pk, by=request.user.pk)
        return Response({"recovery_code": code})

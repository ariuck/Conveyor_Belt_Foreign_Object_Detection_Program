"""컨베이어 화면의 운전 · 정지 규칙. 화면으로 보여 줄 뿐 실제 벨트를 멈추지 않는다.

상태 이름은 docs/13 4장을 따른다. 분류기가 없으므로 불량(NG)은 1건만 나와도 멈춘다.
한 번 멈추면 다음 검사가 정상이어도 사람이 해제할 때까지 멈춘 채로 둔다.
"""

import itertools
import threading
import time
from collections import deque

RESULTS = ("OK", "NG", "UNKNOWN", "ERROR")
PRIORITY = {"RUN": 0, "STOP_QUALITY": 1, "STOP_FAULT": 2, "STOP_SAFETY": 3}   # 큰 쪽이 이긴다
NG_STREAK = 3        # 불량이 이만큼 이어지면 제품이 아니라 원료 · 공정을 의심한다
RECENT = 8

READY = "시작을 누르면 벨트가 움직입니다."


class Line:
    """조회하는 쪽과 화면이 함께 쓰므로 잠그고 바꾼다."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state, self.reason, self.since = "IDLE", READY, time.time()
        self.hand = self.emergency = self.connected = False
        self.stops = 0
        self.counts = dict.fromkeys(RESULTS, 0)
        self.recent = deque(maxlen=RECENT)      # 새 검사가 앞에 온다

    def _set(self, state, reason):
        if state != self.state:
            print(time.strftime("%H:%M:%S"), f"벨트 {self.state} -> {state}", reason, flush=True)
            self.since = time.time()
            self.stops += self.state == "RUN" and state.startswith("STOP")     # 이미 멈춘 뒤 이유만 바뀐 것은 세지 않는다
        self.state, self.reason = state, reason

    def _stop(self, state, reason):
        """더 급한 이유로 멈춰 있으면 그대로 둔다. 대기 중에는 이미 멈춰 있다."""
        if self.state in PRIORITY and PRIORITY[state] >= PRIORITY[self.state]:
            self._set(state, reason)

    def update(self, signal):
        """신호등 상태(SignalLight.read)를 받아 벨트를 움직일지 정한다. 같은 결과가 여러 번 와도 한 번만 센다."""
        status, job_id = signal["status"], signal.get("job_id")
        with self.lock:
            self.connected = status != "START" and not (status == "ERROR" and not job_id)
            if not self.connected:
                self._stop("STOP_FAULT", "검사 결과를 받지 못합니다. 연결을 확인하세요.")
                return
            if status not in RESULTS:
                return
            if self.recent and self.recent[0]["job_id"] == job_id:
                if self.recent[0]["status"] == status:
                    return
                # 60초를 넘겨 오류로 표시한 검사가 뒤늦게 끝났다. 두 번 세지 않는다
                self.counts[self.recent.popleft()["status"]] -= 1
            self.counts[status] += 1
            self.recent.appendleft({"job_id": job_id, "status": status, "at": time.strftime("%H:%M:%S")})
            if status == "NG":
                streak = sum(1 for _ in itertools.takewhile(lambda r: r["status"] == "NG", self.recent))
                self._stop("STOP_QUALITY", f"불량이 {streak}번 이어졌습니다. 원료와 공정을 점검하세요."
                           if streak >= NG_STREAK else "이물을 찾았습니다. 배추를 벨트에서 내리세요.")
            elif status == "ERROR":
                self._stop("STOP_FAULT", "검사하지 못한 배추가 있습니다. 다시 검사하세요.")

    def _blocker(self):
        """지금 해제하거나 시작하면 안 되는 이유. 없으면 None"""
        if self.emergency:
            return "비상정지가 눌려 있습니다."
        if self.hand:
            return "손이 벨트 가까이에 있습니다."
        if not self.connected:
            return "검사 결과를 받지 못하고 있습니다."
        return None

    def act(self, action):
        """화면 버튼. 거절하면 이유를, 처리하면 None 을 돌려준다."""
        with self.lock:
            if action in ("start", "reset"):
                needed = self.state == "IDLE" if action == "start" else self.state.startswith("STOP")
                if not needed:
                    return "멈춘 이유를 확인하고 해제를 먼저 누르세요." if action == "start" else "멈춘 상태가 아닙니다."
                if self._blocker():
                    return self._blocker()
                self._set(*(("RUN", "검사하면서 움직입니다.") if action == "start" else ("IDLE", READY)))
            elif action == "stop":
                if self.state == "RUN":
                    self._set("IDLE", READY)
            elif action in ("hand_on", "hand_off"):
                self.hand = action == "hand_on"
                if self.hand:
                    self._stop("STOP_SAFETY", "손이 벨트 가까이에 들어왔습니다.")
            elif action in ("emergency_on", "emergency_off"):
                self.emergency = action == "emergency_on"
                if self.emergency:
                    self._stop("STOP_SAFETY", "비상정지를 눌렀습니다.")
            elif action == "practice_ng":            # AI 없이 멈춤만 연습한다. 검사 수에는 넣지 않는다
                self._stop("STOP_QUALITY", "[연습] 이물을 찾았습니다. 배추를 벨트에서 내리세요.")
            else:
                return "알 수 없는 버튼입니다."
        return None

    def read(self):
        with self.lock:
            return {"state": self.state, "reason": self.reason, "blocker": self._blocker(), "since": self.since,
                    "hand": self.hand, "emergency": self.emergency, "stops": self.stops,
                    "counts": dict(self.counts), "recent": list(self.recent)}

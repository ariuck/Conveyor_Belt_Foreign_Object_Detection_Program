"""검사 한 건을 신호등 상태로 바꾸는 규칙. 불은 판정이 끝난 검사에만 켠다."""

VERDICTS = {
    "OK": "이물 없음",
    "NG": "이물 발견, 제거 또는 재투입",
    "UNKNOWN": "관리자 확인 필요",
}


def classify(job):
    """(신호등 상태, 안내 문구). 상태 OK · NG · UNKNOWN 은 녹색 · 적색 · 황색, 나머지는 모두 불을 끈다."""
    status, decision = job.get("status"), job.get("decision")
    if status in ("PENDING", "RUNNING"):
        return "RUNNING", "결과 나오는 중"
    if status == "FAILED":   # 작업 실패는 불량이 아니다
        return "ERROR", "검사 실패, 판정 검토 화면에서 재시도"
    if status == "SUCCESS" and decision in VERDICTS:
        return decision, VERDICTS[decision]
    return "ERROR", "알 수 없는 검사 상태"

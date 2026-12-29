"""검사 한 건을 신호등 상태로 바꾸는 규칙. 불은 판정이 끝난 검사에만 켠다."""

VERDICTS = {
    "OK": "이물이 없습니다.",
    "NG": "이물을 찾았습니다. 제거하거나 다시 투입하세요.",
    "UNKNOWN": "판정보류입니다. 관리자 확인이 필요합니다.",
}


def classify(job):
    """(신호등 상태, 안내 문구). 상태 OK · NG · UNKNOWN 은 녹색 · 적색 · 황색, 나머지는 모두 불을 끈다."""
    status, decision = job.get("status"), job.get("decision")
    if status in ("PENDING", "RUNNING"):
        return "RUNNING", "검사하고 있습니다."
    if status == "FAILED":   # 작업 실패는 불량이 아니다
        return "ERROR", "검사하지 못했습니다. 판정 검토 화면에서 재시도하세요."
    if status == "SUCCESS" and decision in VERDICTS:
        return decision, VERDICTS[decision]
    return "ERROR", "알 수 없는 검사 상태입니다."

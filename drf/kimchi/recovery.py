"""복구 코드 — 비밀번호를 잊은 사용자가 관리자 없이 새 비밀번호를 정할 때 본인을 확인하는 값.

가입할 때 이메일을 받지 않고 메일 서버도 없어서 메일로 확인할 수 없다. 그래서 가입할 때 코드를 한 번 보여 주고,
비밀번호를 잊으면 아이디와 이 코드로 바꾼다(A-07). DB 에는 비밀번호처럼 해시만 남아 관리자도 다시 볼 수 없다.
"""
import secrets

from django.contrib.auth.hashers import check_password, make_password

ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"   # 손으로 적을 때 헷갈리는 0 · O · 1 · I · L 은 뺐다


def _clean(code):
    """소문자 · 빈칸 · 줄표 차이는 같은 코드로 본다."""
    return "".join(ch for ch in code.upper() if ch.isalnum())


def issue_code(user):
    """새 코드를 만들어 해시를 user 에 넣고 코드를 돌려준다. 저장은 부르는 쪽이 한다. 예전 코드는 못 쓴다."""
    code = "-".join("".join(secrets.choice(ALPHABET) for _ in range(4)) for _ in range(3))
    user.recovery_code = make_password(_clean(code))
    return code


def is_valid_code(user, code):
    saved = user.recovery_code if user else ""
    if not saved:
        make_password(_clean(code))   # 없는 아이디도 같은 시간이 걸리게 해, 응답 속도로 아이디를 알아낼 수 없게 한다
        return False
    return check_password(_clean(code), saved)

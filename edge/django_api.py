"""장비 프로그램(카메라 · 신호등)이 Django API 를 부를 때 함께 쓰는 코드. Python 표준 라이브러리만 쓴다."""

import getpass
import ipaddress
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def read_password():
    """장비 계정 비밀번호. 파일이나 명령줄에 남지 않게 환경변수 또는 직접 입력으로만 받는다."""
    return os.environ.get("KIMCHI_PASSWORD") or getpass.getpass("비밀번호: ")


def is_inside(host):
    """이 PC 나 공장 안 네트워크의 주소인지. 점이 없는 이름은 인터넷에서 쓸 수 없다."""
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return "." not in host


def check_address(base):
    """비밀번호를 보내기 전에 주소를 확인한다. 인터넷에서는 http 로 보낸 비밀번호가 그대로 보인다."""
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConnectionError(f"서버 주소는 https:// 부터 적어야 함: {base}")
    if parts.scheme == "http" and not is_inside(parts.hostname):
        raise ConnectionError(f"인터넷에 있는 서버는 http 가 아니라 https 로 적어야 함: https://{parts.netloc}")


class ServerError(Exception):
    """서버가 오류로 답했다. code 는 Django 가 보낸 오류 코드."""

    def __init__(self, status, code, message):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status, self.code = status, code


class Server:
    """Access 토큰이 만료되면 다시 로그인하고 같은 요청을 한 번 더 보낸다."""

    def __init__(self, base, username, password, timeout=30):
        self.base, self.username, self.password, self.timeout = base.rstrip("/"), username, password, timeout
        self.token = None

    def _send(self, path, body=None, content_type="application/json"):
        """body 가 없으면 GET, 있으면 POST. 본문이 없는 응답(204)은 None"""
        headers = {"Content-Type": content_type, "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"{self.base}/api/v1/{path}", data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                try:
                    return json.loads(raw) if raw else None
                except ValueError:   # 주소가 틀려 다른 프로그램이 답한 경우
                    raise ServerError(response.status, "NOT_JSON", "김치 서버의 응답이 아님, 주소 확인 필요") from None
        except urllib.error.HTTPError as exc:
            try:
                data = json.loads(exc.read())
            except ValueError:
                data = {}
            message = data.get("message") or data.get("error_message") or data.get("detail") or exc.reason
            raise ServerError(exc.code, data.get("code", ""), message) from exc

    def login(self):
        check_address(self.base)
        self.token = None
        body = json.dumps({"username": self.username, "password": self.password}).encode()
        self.token = self._send("auth/login/", body)["access"]

    def call(self, path, body=None, content_type="application/json"):
        try:
            return self._send(path, body, content_type)
        except ServerError as exc:
            if exc.status != 401:
                raise
            self.login()
            return self._send(path, body, content_type)

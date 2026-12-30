"""화면 파일 주소에 내용으로 만든 번호를 붙인다 (common.css?v=1a2b3c4d).

브라우저는 한 번 받은 CSS · JS 를 저장해 두고 다시 쓴다. 주소가 같으면 새로 배포해도 예전 CSS 가 새 화면에 섞여
모양이 깨진다. 내용이 바뀔 때 주소도 바뀌면 항상 새 파일을 받는다.
"""
import hashlib
import os

from django.contrib.staticfiles import finders
from django.contrib.staticfiles.storage import StaticFilesStorage

_versions = {}   # 파일 경로 → (고친 시각, 번호). 요청마다 파일을 다시 읽지 않는다


def file_version(path):
    modified = os.stat(path).st_mtime_ns
    if _versions.get(path, (None,))[0] != modified:
        with open(path, "rb") as f:
            _versions[path] = (modified, hashlib.sha256(f.read()).hexdigest()[:8])
    return _versions[path][1]


class VersionedStaticFilesStorage(StaticFilesStorage):
    def url(self, name):
        url = super().url(name)
        path = finders.find(name) if name else None
        return f"{url}?v={file_version(path)}" if path and os.path.isfile(path) else url

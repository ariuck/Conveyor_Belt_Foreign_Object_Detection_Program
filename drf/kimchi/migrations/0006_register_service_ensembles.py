"""조합 검출기 ens_soup3(PC GPU 서비스) · ens_v11_2(최종 모델)를 AIModel 에 등록한다.

등록이 없으면 검사 결과의 ai_model 이 NULL 로 남는다. 사용 버전(is_active)은 바꾸지 않는다 — 관리자 화면에서 전환한다.
"""
from django.db import migrations

KEY = "yolo11s_cabbage"
NAMES = {
    "ens_soup3": "배추 이물검출 YOLO11s 조합 ens_soup3 (평균 모델 3개)",
    "ens_v11_2": "배추 이물검출 YOLO11s 조합 ens_v11_2 (최종 모델, 갈변 전담 포함 12개)",
}


def register(apps, schema_editor):
    for version, name in NAMES.items():
        apps.get_model("kimchi", "AIModel").objects.get_or_create(model_key=KEY, version=version, defaults=dict(name=name, is_active=False))


class Migration(migrations.Migration):
    dependencies = [("kimchi", "0005_register_ens_v8")]
    # 되돌릴 때 지우지 않는다: 관리자 화면에서 먼저 등록했거나 검사 결과가 이미 가리키는 행일 수 있다
    operations = [migrations.RunPython(register, migrations.RunPython.noop)]

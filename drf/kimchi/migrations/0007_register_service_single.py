"""EC2 · Jetson 이 쓰는 단일 모델 exp268 을 AIModel 에 등록한다.

등록이 없으면 검사 결과의 ai_model 이 NULL 로 남는다. 사용 버전(is_active)은 바꾸지 않는다 — 관리자 화면에서 전환한다.
"""
from django.db import migrations

KEY, VERSION = "yolo11s_cabbage", "exp268"


def register(apps, schema_editor):
    apps.get_model("kimchi", "AIModel").objects.get_or_create(
        model_key=KEY, version=VERSION, defaults=dict(name="배추 이물검출 YOLO11s exp268 (Jetson · EC2)", is_active=False),
    )


class Migration(migrations.Migration):
    dependencies = [("kimchi", "0006_register_service_ensembles")]
    # 되돌릴 때 지우지 않는다: 검사 결과가 이미 가리키는 행일 수 있다
    operations = [migrations.RunPython(register, migrations.RunPython.noop)]

"""학습한 모델(.pt)을 ONNX 형식으로 바꾼다. Dockerfile.jetson 이 이미지를 만들 때 실행한다.

사용법: python deploy/jetson/export_onnx.py service_single.pt best.onnx
"""
import shutil
import sys

from ultralytics import YOLO


def main(source, target):
    # dynamic: 사진 비율마다 입력 크기가 달라도 되게 한다. 고정하면 여백이 달라져 PC 와 결과가 어긋난다.
    made = YOLO(source).export(format="onnx", imgsz=2240, dynamic=True, simplify=False, opset=20, device="cpu")
    shutil.move(made, target)
    print(f"변환 완료: {target}")


if __name__ == "__main__":
    main(*sys.argv[1:])

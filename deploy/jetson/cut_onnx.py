"""GPU 용으로 바꾸기 전에 ONNX 모델의 마지막 좌표 계산을 뺀다. 뺀 계산은 ai-server/jetson/trt_session.py 의 to_boxes 가 한다.

사용법: python deploy/jetson/cut_onnx.py best.onnx cut.onnx   (onnx 가 필요하다)
"""
import sys

from onnx.utils import extract_model

# 칸 중심에서 네 변까지의 거리, Class 별 확신도 (YOLO11 의 마지막 검출층)
OUTPUTS = ["/model.23/dfl/Reshape_1_output_0", "/model.23/Sigmoid_output_0"]

if __name__ == "__main__":
    extract_model(sys.argv[1], sys.argv[2], ["images"], OUTPUTS)

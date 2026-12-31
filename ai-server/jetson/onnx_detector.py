"""ONNX 형식 모델로 이물을 찾는다. PyTorch · Ultralytics 가 필요 없어 저장공간이 작은 Jetson 에서 쓴다.

GPU 용 모델 파일(.engine)을 함께 주면 Jetson GPU 로 추론한다.
사진 크기 맞추기와 겹친 상자 정리(NMS)는 Ultralytics 의 predict 와 같은 순서 · 같은 값으로 맞췄다.
모델 파일은 deploy/jetson/export_onnx.py 가 service_single.pt 로 만든다.
"""
import ast

import cv2
import numpy as np
import onnxruntime as ort

STRIDE = 32            # 모델 입력의 가로 · 세로는 32의 배수여야 한다
PADDING_COLOR = 114
NMS_IOU = 0.7          # 같은 Class 상자가 이보다 많이 겹치면 확신도가 높은 것만 남긴다
MAX_DETECTIONS = 300
MAX_ENGINE_ERROR = 0.05   # 시험 그림에서 GPU 와 CPU 의 확신도가 이보다 다르면 다른 모델로 본다


def fit_to_input(img, imgsz):
    """긴 변을 imgsz 로 맞추고 32의 배수가 되도록 회색 여백을 채운다. (입력 사진, 배율, 왼쪽 여백, 위 여백)"""
    h, w = img.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_w, pad_h = (imgsz - new_w) % STRIDE / 2, (imgsz - new_h) % STRIDE / 2
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = round(pad_w - 0.1), round(pad_h - 0.1)
    img = cv2.copyMakeBorder(img, top, round(pad_h + 0.1), left, round(pad_w + 0.1),
                             cv2.BORDER_CONSTANT, value=(PADDING_COLOR,) * 3)
    return img, scale, left, top


def remove_overlaps(boxes, scores):
    """확신도 높은 순으로 보면서 많이 겹친 상자를 지운다. 남길 상자의 번호를 돌려준다. boxes 는 [x1, y1, x2, y2]"""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        overlap_w = np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0])
        overlap_h = np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1])
        overlap = overlap_w.clip(0) * overlap_h.clip(0)
        order = rest[overlap <= NMS_IOU * (area[best] + area[rest] - overlap)]
    return np.array(keep, dtype=int)


class OnnxDetector:
    def __init__(self, path, imgsz, conf, engine=None):
        self.imgsz, self.conf = imgsz, conf
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # 변환할 때 모델 파일에 함께 저장된 Class 이름표
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.gpu = None
        if engine:
            from jetson.trt_session import TrtSession   # TensorRT 는 Jetson 에만 있다

            self.gpu = TrtSession(engine)
            self.check_same_model()

    def check_same_model(self):
        """GPU 용 파일이 이 ONNX 모델로 만든 것인지 시험 그림의 확신도로 확인한다"""
        img = np.full((2704, 4848, 3), 200, np.uint8)
        cv2.circle(img, (2424, 1352), 180, (90, 90, 90), -1)
        data = self.to_input(img)[0]
        cpu, gpu = (s.run(None, {self.input_name: data})[0][0, 4:].max(1) for s in (self.session, self.gpu))
        if np.abs(cpu - gpu).max() > MAX_ENGINE_ERROR:
            raise ValueError("GPU 용 모델 파일이 ONNX 모델과 다름. deploy/jetson/make_engine.sh 로 다시 만들어야 함")

    def to_input(self, img):
        fitted, scale, left, top = fit_to_input(img, self.imgsz)
        rgb = fitted[:, :, ::-1].transpose(2, 0, 1)[None]
        return np.ascontiguousarray(rgb, dtype=np.float32) / 255, scale, left, top

    def predict(self, img):
        """BGR 사진 → [(Class 번호, 신뢰도, 0~1 비율 [x1, y1, x2, y2])]. 신뢰도 높은 순"""
        h, w = img.shape[:2]
        data, scale, left, top = self.to_input(img)
        # GPU 용 파일은 정해 둔 크기만 받는다. 범위를 벗어난 사진은 느리더라도 CPU 로 처리한다.
        session = self.gpu if self.gpu and self.gpu.accepts(data.shape) else self.session
        output = session.run(None, {self.input_name: data})[0][0]

        # output: 한 열이 후보 1개 = 중심 x, 중심 y, 너비, 높이, Class 별 확신도
        class_ids, scores = output[4:].argmax(0), output[4:].max(0)
        candidate = scores > self.conf
        class_ids, scores = class_ids[candidate], scores[candidate]
        center, half = output[:2, candidate].T, output[2:4, candidate].T / 2
        boxes = np.hstack([center - half, center + half])

        # Class 마다 멀리 떨어뜨려 놓고 한 번에 정리하면 다른 Class 끼리는 겹치지 않는다
        apart = class_ids[:, None] * (self.imgsz * 4)
        keep = remove_overlaps(boxes + apart, scores)[:MAX_DETECTIONS]
        boxes = (boxes[keep] - (left, top, left, top)) / scale / (w, h, w, h)
        return [(int(c), float(s), b.tolist()) for c, s, b in zip(class_ids[keep], scores[keep], boxes.clip(0, 1))]

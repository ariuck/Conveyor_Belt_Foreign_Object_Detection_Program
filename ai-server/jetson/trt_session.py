"""Jetson GPU 에서 TensorRT 로 추론한다. onnxruntime 의 세션과 같은 방법(run)으로 부른다.

TensorRT 와 CUDA 는 용량이 커서 이미지에 넣지 않고 Jetson 에 설치된 것을 연결해 쓴다 (deploy/common/update.sh).
GPU 용 모델 파일(.engine)은 deploy/jetson/make_engine.sh 로 만든다.
"""
import ctypes

import numpy as np
import tensorrt as trt

STRIDES = 8, 16, 32   # 모델이 사진을 나눠 보는 칸의 크기

cuda = ctypes.CDLL("libcudart.so.12")


def check(code):
    if code:
        raise RuntimeError(f"CUDA 오류 {code}")


def to_boxes(distances, scores, height, width):
    """칸 중심에서 네 변까지의 거리를 상자(중심 x, 중심 y, 너비, 높이)로 바꿔 ONNX 모델과 같은 출력을 만든다.

    GPU 는 16비트로 계산해 큰 좌표가 1픽셀 단위로 반올림된다. 그래서 이 계산은 GPU 에서 빼고 여기서 32비트로 한다.
    """
    centers, sizes = [], []
    for s in STRIDES:
        y, x = np.mgrid[:height // s, :width // s].reshape(2, -1) + 0.5
        centers.append(np.stack([x, y]))
        sizes.append(np.full(x.size, s))
    center, size = np.concatenate(centers, 1).astype(np.float32), np.concatenate(sizes).astype(np.float32)
    left_top, right_bottom = distances[0, :2], distances[0, 2:]
    boxes = np.concatenate([center + (right_bottom - left_top) / 2, left_top + right_bottom]) * size
    return np.concatenate([boxes, scores[0]])[None]


class SharedArray:
    """CPU 와 GPU 가 함께 보는 배열. Jetson 은 둘이 같은 메모리를 쓴다."""

    def __init__(self, shape):
        self.pointer, count = ctypes.c_void_p(), int(np.prod(shape))
        check(cuda.cudaMallocManaged(ctypes.byref(self.pointer), ctypes.c_size_t(count * 4), 1))
        self.array = np.ctypeslib.as_array(ctypes.cast(self.pointer, ctypes.POINTER(ctypes.c_float)), (count,)).reshape(shape)

    def free(self):
        self.array = None
        check(cuda.cudaFree(self.pointer))


class TrtSession:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"GPU 용 모델 파일을 읽지 못함: {path}")
        self.context, self.stream = self.engine.create_execution_context(), ctypes.c_void_p()
        check(cuda.cudaStreamCreate(ctypes.byref(self.stream)))
        self.input_name, *self.output_names = (self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors))
        self.input, self.outputs = None, []
        smallest, _, largest = self.engine.get_tensor_profile_shape(self.input_name, 0)
        self.smallest, self.largest = tuple(smallest), tuple(largest)

    def accepts(self, shape):
        """변환할 때 정한 크기 범위 안의 입력인지 확인한다"""
        return all(a <= n <= b for a, n, b in zip(self.smallest, shape, self.largest))

    def prepare(self, shape):
        """입력 크기가 바뀔 때만 배열을 새로 만든다"""
        for old in filter(None, (self.input, *self.outputs)):
            old.free()
        self.input, self.outputs = None, []
        if not self.context.set_input_shape(self.input_name, shape):
            raise RuntimeError(f"GPU 용 모델이 받지 못하는 입력 크기: {shape}")
        self.input = SharedArray(shape)
        self.outputs = [SharedArray(tuple(self.context.get_tensor_shape(name))) for name in self.output_names]
        for name, memory in zip((self.input_name, *self.output_names), (self.input, *self.outputs)):
            self.context.set_tensor_address(name, memory.pointer.value)

    def run(self, _outputs, inputs):
        data = inputs[self.input_name]
        if self.input is None or self.input.array.shape != data.shape:
            self.prepare(data.shape)
        self.input.array[:] = data
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("GPU 추론 실패")
        check(cuda.cudaStreamSynchronize(self.stream))
        # 거리는 줄이 4개, 확신도는 Class 수만큼이다
        distances, scores = sorted((o.array for o in self.outputs), key=lambda a: a.shape[1])
        return [to_boxes(distances, scores, *data.shape[2:])]

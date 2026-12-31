#!/usr/bin/env bash
# [내 PC] 서비스 모델을 Jetson GPU 용 파일로 바꾼다. 모델이나 Jetson 의 TensorRT 버전을 바꿨을 때만 실행한다.
# 사용법: bash deploy/jetson/make_engine.sh <best.onnx>   (ONNX 파일은 deploy/jetson/export_onnx.py 로 만든다)
# 준비물: ~/.config/kimchi/target 의 JETSON_HOST, onnx 가 설치된 Python (PYTHON=경로 로 바꿀 수 있다)
# 약 2분 걸리고, 그동안 Jetson 의 검사가 느려진다.

set -euo pipefail
cd "$(dirname "$0")/../.."
ONNX="${1:?ONNX 파일을 입력하세요}"
TARGET=ai/detection/models/final/service_single_jetson.engine
# shellcheck source=/dev/null
source "$HOME/.config/kimchi/target"
HOST="${JETSON_HOST:?target 파일에 JETSON_HOST가 없습니다}"
SSH_OPTIONS=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=20)

# 입력은 가로 2240, 세로 1280 ~ 1600. 배추 사진(4848x2704)은 1280, 다흥 카메라(2944x1728)는 1344 가 된다.
SHAPE=images:1x3x
# 0 은 가장 빨리 변환하는 설정이다. 1 로 올리면 변환이 1분 23초에서 11분으로 늘고, 추론은 0.10초에서 0.06초로 준다.
OPTIONS="--fp16 --builderOptimizationLevel=0"
OPTIONS+=" --minShapes=${SHAPE}1280x2240 --optShapes=${SHAPE}1344x2240 --maxShapes=${SHAPE}1600x2240 --shapes=${SHAPE}1344x2240 --duration=5"

CUT="$(mktemp --suffix=.onnx)"
"${PYTHON:-python3}" deploy/jetson/cut_onnx.py "$ONNX" "$CUT"
DIR="$(ssh "${SSH_OPTIONS[@]}" "$HOST" 'mktemp -d ~/kimchi_engine.XXXXXX')"
trap 'ssh "${SSH_OPTIONS[@]}" "$HOST" "rm -rf $DIR"; rm -f "$CUT"' EXIT
scp "${SSH_OPTIONS[@]}" "$CUT" "$HOST:$DIR/best.onnx"
# 메모리가 모자라면 검사 서비스가 아니라 이 작업이 먼저 꺼지게 한다
ssh "${SSH_OPTIONS[@]}" "$HOST" "echo 1000 > /proc/self/oom_score_adj
  nice /usr/src/tensorrt/bin/trtexec --onnx=$DIR/best.onnx --saveEngine=$DIR/best.engine $OPTIONS" | grep -E 'Engine built|Throughput|PASSED|FAILED'
scp "${SSH_OPTIONS[@]}" "$HOST:$DIR/best.engine" "$TARGET"
echo "만든 파일: $TARGET"

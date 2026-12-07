#!/usr/bin/env bash
set -euo pipefail
: "${PIKA_CONTAINER:?Set PIKA_CONTAINER to an eligible existing Ref2VA container}"
: "${PIKA_NPUS:?Set PIKA_NPUS to idle physical devices, for example 4,5,6,7}"
: "${PIKA_MODEL_ROOT:?Set PIKA_MODEL_ROOT to the directory containing model weights}"
ROOT="$PIKA_MODEL_ROOT"
PORT=${PIKA_PORT:-30198}
IFS=, read -ra devices <<< "$PIKA_NPUS"
n=${#devices[@]}
docker exec -e ASCEND_RT_VISIBLE_DEVICES="$PIKA_NPUS" \
  -e HCCL_NPU_SOCKET_PORT_RANGE=auto -e HCCL_HOST_SOCKET_PORT_RANGE=auto \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True "$PIKA_CONTAINER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /usr/local/python3.12.13/bin/sglang serve --model-path "$1/MiniMax-H3" \
      --model-type diffusion --model-variant ref2va --num-gpus "$2" --tp-size "$2" --sp-degree 1 \
      --dit-cpu-offload true --text-encoder-cpu-offload true --vae-cpu-offload true \
      --pin-cpu-memory false --performance-mode speed --warmup-mode off --host 127.0.0.1 \
      --port "$3" --master-port "$((3+1000))" --scheduler-port "$((3+1100))"
  ' launch "$ROOT" "$n" "$PORT" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for ((i=0;i<160;i++)); do
  kill -0 "$pid"
  if curl -fsS --max-time 5 "http://127.0.0.1:$PORT/v1/list_loras" >/dev/null; then break; fi
  sleep 4
done
curl -fsS --max-time 900 -H 'Content-Type: application/json' \
  -d "{\"lora_nickname\":\"pika-ref2va-4step\",\"lora_path\":\"$ROOT/models/Pika-H3-Flex-Turbo-LoRA/pika_h3_flex_turbo_4step_ref2va.safetensors\",\"target\":\"transformer\",\"strength\":1}" \
  "http://127.0.0.1:$PORT/v1/set_lora"
wait "$pid"


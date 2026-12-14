#!/usr/bin/env bash
# Launch local vLLM OpenAI-compatible server(s) for supported model profiles:
#   bash scripts/serve_vllm.sh qwen3_vl_32b       # 4x3090 TP=4 @ :8000 (default)
#   bash scripts/serve_vllm.sh qwen3_vl_4b        # 1x3090 TP=1 @ :8000 (lightweight)
#   bash scripts/serve_vllm.sh pathor1_qwen3_14b  # Dual server: Patho-R1-7B (GPU 0 @ :8000) + Qwen3-14B (GPU 1,2 @ :8001)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PROFILE="${1:-${PROFILE:-qwen3_vl_32b}}"
HOST="${HOST:-127.0.0.1}"

export PYTHONPATH="${SCRIPT_DIR}/_vllm_shim:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

case "${PROFILE}" in
  qwen3_vl_32b)
    MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3-VL-32B-Instruct}"
    SERVED_NAME="${SERVED_NAME:-Qwen3-VL-32B-Instruct}"
    GPUS="${GPUS:-0,1,2,3}"
    TP_SIZE="${TP_SIZE:-4}"
    PORT="${PORT:-8000}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
    echo "[vLLM] Profile=qwen3_vl_32b | GPUs=${GPUS} | http://${HOST}:${PORT}/v1"
    CUDA_VISIBLE_DEVICES="${GPUS}" exec "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" \
      --served-model-name "${SERVED_NAME}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --host "${HOST}" --port "${PORT}" \
      --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs 8 \
      --gpu-memory-utilization 0.88 --limit-mm-per-prompt '{"image": 8}'
    ;;

  qwen3_vl_4b)
    MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3-VL-4B-Instruct}"
    SERVED_NAME="${SERVED_NAME:-Qwen3-VL-4B-Instruct}"
    GPUS="${GPUS:-0}"
    TP_SIZE="${TP_SIZE:-1}"
    PORT="${PORT:-8000}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
    echo "[vLLM] Profile=qwen3_vl_4b | GPUs=${GPUS} | http://${HOST}:${PORT}/v1"
    CUDA_VISIBLE_DEVICES="${GPUS}" exec "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
      --model "${MODEL_PATH}" \
      --served-model-name "${SERVED_NAME}" \
      --tensor-parallel-size "${TP_SIZE}" \
      --host "${HOST}" --port "${PORT}" \
      --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs 16 \
      --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 8}'
    ;;

  pathor1_qwen3_14b)
    PERC_MODEL="${PERC_MODEL:-/path/to/Patho-R1-7B}"
    EXEC_MODEL="${EXEC_MODEL:-/path/to/Qwen3-14B}"
    PERC_GPU="${PERC_GPU:-0}"
    EXEC_GPUS="${EXEC_GPUS:-1,2}"
    PERC_PORT="${PERC_PORT:-8000}"
    EXEC_PORT="${EXEC_PORT:-8001}"
    echo "[vLLM] Profile=pathor1_qwen3_14b (Decoupled Perceptor / Executor):"
    echo "  Perceptor: Patho-R1-7B on GPU ${PERC_GPU} -> http://${HOST}:${PERC_PORT}/v1"
    echo "  Executor:  Qwen3-14B   on GPUs ${EXEC_GPUS} -> http://${HOST}:${EXEC_PORT}/v1"

    CUDA_VISIBLE_DEVICES="${PERC_GPU}" "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
      --model "${PERC_MODEL}" \
      --served-model-name "Patho-R1-7B" \
      --tensor-parallel-size 1 \
      --host "${HOST}" --port "${PERC_PORT}" \
      --dtype bfloat16 --max-model-len 12288 --max-num-seqs 8 \
      --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image": 8}' &
    PID1=$!

    CUDA_VISIBLE_DEVICES="${EXEC_GPUS}" "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server \
      --model "${EXEC_MODEL}" \
      --served-model-name "Qwen3-14B" \
      --tensor-parallel-size 2 \
      --host "${HOST}" --port "${EXEC_PORT}" \
      --dtype bfloat16 --max-model-len 16384 --max-num-seqs 16 \
      --gpu-memory-utilization 0.85 &
    PID2=$!

    trap 'kill "${PID1}" "${PID2}" 2>/dev/null || true' EXIT INT TERM
    wait
    ;;

  *)
    echo "Unknown profile: ${PROFILE}. Choose from: qwen3_vl_32b | qwen3_vl_4b | pathor1_qwen3_14b" >&2
    exit 1
    ;;
esac

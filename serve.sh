#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch DeepSeek-V4.1-Flash V2 / F2 FITQ-t3 on 2x 80 GiB SM80 GPUs (TP=2).
set -euo pipefail

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the local checkpoint directory (including Engram shards)}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v41-v2-fitq}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
ENABLE_VISION="${ENABLE_VISION:-0}"
ENABLE_DSPARK="${ENABLE_DSPARK:-1}"
ENABLE_SLEEP_MODE="${ENABLE_SLEEP_MODE:-0}"
KV_OFFLOAD_GIB="${KV_OFFLOAD_GIB:-8}"

if [[ "$ENABLE_VISION" == "1" ]]; then
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.99}"
  export VLLM_ENABLE_STARTUP_PLAN="${VLLM_ENABLE_STARTUP_PLAN:-0}"
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.975}"
  export VLLM_ENABLE_STARTUP_PLAN="${VLLM_ENABLE_STARTUP_PLAN:-1}"
fi

export VLLM_DSV41_SM80_MXFP8_MODE="${VLLM_DSV41_SM80_MXFP8_MODE:-marlin}"
export VLLM_MARLIN_USE_ATOMIC_ADD="${VLLM_MARLIN_USE_ATOMIC_ADD:-1}"
export VLLM_DSV41_ALLOW_PCIE_P2P="${VLLM_DSV41_ALLOW_PCIE_P2P:-0}"
export VLLM_DSV41_ENGRAM_IO_THREADS="${VLLM_DSV41_ENGRAM_IO_THREADS:-0}"
export VLLM_SPEC_ALLOW_MIN_P="${VLLM_SPEC_ALLOW_MIN_P:-1}"

ARGS=(
  serve "$MODEL_DIR"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --tensor-parallel-size "$TP_SIZE"
  --max-model-len "$MAX_MODEL_LEN"
  --tokenizer-mode deepseek_v41
  --reasoning-parser deepseek_v41
  --tool-call-parser deepseek_v41
  --enable-auto-tool-choice
  --kv-cache-dtype fp8
  --engram-config '{"disk_offload":true}'
  --kernel-config '{"enable_flashinfer_autotune":false}'
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --max-num-batched-tokens 2048
  --max-num-seqs 8
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --trust-remote-code
  -cc '{"max_prefill_cudagraph_capture_tokens":48}'
  --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"}'
)

if [[ "$ENABLE_VISION" != "1" ]]; then
  ARGS+=(--language-model-only)
fi

if [[ "$KV_OFFLOAD_GIB" != "0" ]]; then
  ARGS+=(--kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_GIB")
fi

if [[ "$ENABLE_DSPARK" == "1" ]]; then
  ARGS+=(--speculative-config '{"method":"dspark","num_speculative_tokens":5}')
fi

if [[ "$ENABLE_SLEEP_MODE" == "1" ]]; then
  export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-1}"
  ARGS+=(
    --enable-sleep-mode
    --sleep-preserve-parameter-names 'draft.*'
    --enable-nccl-comm-suspend
  )
fi

exec vllm "${ARGS[@]}" "$@"

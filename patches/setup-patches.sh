#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Apply DeepSeek-V4.1-Flash SM80 + FITQ hybrid MoE patches to a vLLM 0.35.0 Python environment (idempotent).
# Env:
#   PYTHON_BIN : path to python binary (default: $ENV_DIR/bin/python if ENV_DIR is set, else python3)
#   ENV_DIR    : optional virtualenv root
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -n "${ENV_DIR:-}" ]]; then
  PY="$ENV_DIR/bin/python"
else
  PY="$(command -v python3)"
fi

SP=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
VLLM_ROOT="$SP/vllm"
if [[ ! -d "$VLLM_ROOT" ]]; then
  echo "ERROR: vllm package not found at $VLLM_ROOT" >&2
  exit 1
fi

"$PY" "$HERE/apply_patches.py" "$VLLM_ROOT"

# Non-GPU import verification (does not initialize CUDA).
CUDA_VISIBLE_DEVICES="" "$PY" -c "
from vllm.config.engram import EngramConfig
from vllm.models.deepseek_v41.common.disk_engram import (
    DiskEngramStager,
    DiskOffloadEngramTable,
    has_disk_engram_tensors,
    iter_disk_engram_shard,
)
from vllm.models.deepseek_v41.nvidia.model import (
    resolve_layer_n_routed_experts,
    resolve_max_n_routed_experts,
)
from vllm.models.deepseek_v41.nvidia.fitq_moe import (
    FitqHybrid2BucketMoEMethod,
    FitqTP2MoEMethod,
    maybe_fitq_hybrid_moe_method,
)
from vllm.models.deepseek_v41.nvidia.quantization import sm80_mxfp8_mode
print('import sanity OK: sm80_mxfp8_mode default =', sm80_mxfp8_mode())
"

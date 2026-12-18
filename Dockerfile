# SPDX-License-Identifier: Apache-2.0
# vLLM 0.35.0 + DeepSeek-V4.1-Flash SM80 Disk-Engram & FITQ 1.0 Hybrid 2-Bucket MoE
#
# Verified target: 2x 80 GiB NVIDIA Ampere (sm_80, e.g., CMP 170HX / A100) at TP=2.
#
# Building with a local fitq_csrc directory (optional — otherwise mount _fitq_C.so at
# runtime via -e VLLM_DSV41_FITQ_EXT=/path/to/_fitq_C.so):
#   docker build --build-arg BUILD_FITQ_EXT=1 \
#     --build-context fitq_csrc=/path/to/fitq_csrc \
#     -t vllm-dsv41-fitq:0.35.0-sm80 .

ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0
FROM ${BASE_IMAGE}

USER root
WORKDIR /opt/vllm-dsv41-fitq

COPY patches/ /opt/vllm-dsv41-fitq/patches/
COPY scripts/ /opt/vllm-dsv41-fitq/scripts/
COPY serve.sh /opt/vllm-dsv41-fitq/serve.sh
COPY LICENSE NOTICE /opt/vllm-dsv41-fitq/

RUN chmod +x /opt/vllm-dsv41-fitq/patches/setup-patches.sh \
             /opt/vllm-dsv41-fitq/scripts/fetch_engram.sh \
             /opt/vllm-dsv41-fitq/serve.sh \
 && PYTHON_BIN="$(command -v python3)" /opt/vllm-dsv41-fitq/patches/setup-patches.sh

# Optional: compile _fitq_C.so at image build time when a fitq_csrc build context is supplied.
ARG BUILD_FITQ_EXT=0
ARG TORCH_CUDA_ARCH_LIST=8.0
ARG MAX_JOBS=4
RUN --mount=type=bind,source=.,target=/tmp/ctx \
    if [ "${BUILD_FITQ_EXT}" = "1" ]; then \
      if [ ! -d /tmp/ctx/fitq_csrc ]; then \
        echo "ERROR: BUILD_FITQ_EXT=1 requires fitq_csrc/ in build context" >&2; \
        exit 1; \
      fi; \
      VLLM_FITQ_DST="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/vllm/models/deepseek_v41/nvidia/_fitq_C.so"; \
      python3 /opt/vllm-dsv41-fitq/scripts/build_fitq_ext.py \
        --src /tmp/ctx/fitq_csrc \
        --out "${VLLM_FITQ_DST}" \
        --arch "${TORCH_CUDA_ARCH_LIST}" \
        --max-jobs "${MAX_JOBS}"; \
    fi

# Recommended SM80 defaults (override at runtime as needed)
ENV VLLM_DSV41_SM80_MXFP8_MODE=marlin \
    VLLM_MARLIN_USE_ATOMIC_ADD=1 \
    VLLM_DSV41_ALLOW_PCIE_P2P=0 \
    VLLM_DSV41_ENGRAM_IO_THREADS=0

ENTRYPOINT ["/opt/vllm-dsv41-fitq/serve.sh"]

# vllm-dsv41-fitq

Idempotent **vLLM 0.35.0** patches and Docker recipe for serving pruned + hybrid **MXFP4 / FITQ 1.0 (`t3`, 3.0 bpw)** `DeepSeek-V4.1-Flash` checkpoints with **Disk-Offloaded Engram** and **DSpark (`k=5`)** on **`2× 80 GiB` NVIDIA Ampere (`sm_80`)** GPUs.

> **Hardware verification scope:** Verified end-to-end on **`2× NVIDIA CMP 170HX 80 GiB` (`sm_80`, `TP=2`, PCIe Gen4 ×8)**. `FitqTP2MoEMethod` supports `TP ∈ {1, 2, 4}` tile slicing (`I_local` divisible by `rot_out=128`), and `A100 80 GiB` (`sm_80`) shares the same architecture; Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and other TP layouts are **not yet hardware-verified**.

---

## What the Patches Add (`vLLM 0.35.0`)

`patches/apply_patches.py` applies 13 anchored, idempotent edits (backing up `.orig` files and AST-checking every modified module):

1. **Zero-mmap Disk-Offloaded Engram (`#1–#6`)** — Streams the two `~95 GiB` FP8 Engram tables (`layers.1`, `layers.14`) directly from NVMe via `posix_fadvise(WILLNEED)` + `os.preadv` (`0 B` host RAM table, CUDA-graph safe).
2. **SM80 Dense MXFP8 VRAM Diet (`#7`)** — `VLLM_DSV41_SM80_MXFP8_MODE=marlin` keeps BF16 only on `wo_a` and runs Marlin W8A16 FP8 on all other dense MXFP8 linears, saving `~8.5 GiB/GPU`.
3. **Ampere TP Communication & Asymmetric SM Guard (`#8–#9`)** — Optional `VLLM_DSV41_ALLOW_PCIE_P2P=1` gate and TP-minimum CTA sync for cards with asymmetric SM counts.
4. **Non-Uniform Per-Layer Routed Experts (`#5`, `#10`)** — Reads `n_routed_experts_per_layer` (`K_l`) from `config.json` and widens the Triton `_dsv4_topk_kernel` guard.
5. **Output-Only Sliding-Window `repeat_last_n` (`#11`)** — Applies `repetition_penalty` only to the last `N` generated output tokens without penalizing prompt UUIDs/numbers (`0` disables, `-1`/omitted keeps stock vLLM behavior).
6. **FITQ 1.0 Hybrid 2-Bucket MoE (`#12`)** — Adds `FitqTP2MoEMethod` (pure Cold FITQ `t3`) and `FitqHybrid2BucketMoEMethod` (Hot MXFP4 via Marlin + Cold FITQ `t3` via `_fitq_C.fitq_moe_fused`, INT8 `A8` activations, native `-1` index skipping, zero host sync, shared GPU workspace, CUDA Graph bit-exact).
7. **DSpark Startup VRAM Fix (`#13`)** — Skips throwaway duplicate `VocabParallelEmbedding` / `ParallelLMHead` allocations during draft init (`-1.23 GiB/GPU` transient peak).

---

## Native Extension Requirement (`_fitq_C.so`)

Cold FITQ `t3` layers dispatch to the native PyTorch CUDA extension `_fitq_C.so` (exposing `torch.ops._fitq_C.fitq_moe_fused` and `fitq_moe_workspace_size`).

**`_fitq_C.so` and `fitq_csrc/` are intentionally NOT vendored in this repository** to keep this repo 100% clean Apache-2.0. Supply `_fitq_C.so` in one of two ways:

1. **Runtime mount (recommended):** Mount a prebuilt `_fitq_C.so` matching your image's PyTorch/CUDA ABI and set:
   ```bash
   -e VLLM_DSV41_FITQ_EXT=/opt/ext/_fitq_C.so
   ```
2. **Build-time compilation:** Place a locally obtained `fitq_csrc/` source directory (`module.cpp`, `engram_fetch.cpp`, `dequant.cu`, `gemm_a8.cu`, `gemv_a8.cu`, `had_quant.cu`, `lookup.cu`, `moe_fused.cu`, headers — from a FITQ-enabled `Morrowmake/vllm-cmp170hx` source tree) into the build context and pass `--build-arg BUILD_FITQ_EXT=1`:
   ```bash
   docker build \
     --build-arg BUILD_FITQ_EXT=1 \
     --build-arg TORCH_CUDA_ARCH_LIST=8.0 \
     -t vllm-dsv41-fitq:0.35.0-sm80 .
   ```

---

## Quick Start (Docker)

### 1. Download Checkpoint + Official Engram Shards

The hybrid checkpoint omits the two unchanged `~95 GiB` official Engram shards (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`). Download the hybrid checkpoint, then pull or hardlink the two Engram shards from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214):

```bash
MODEL_DIR=./DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3

# 1. Download the ~143.6 GiB hybrid checkpoint
hf download Modcall/DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3 --local-dir "$MODEL_DIR"

# 2. Fetch the two official Engram shards (~190 GiB) — or use --from-local <OFFICIAL_1214_DIR>
./scripts/fetch_engram.sh "$MODEL_DIR" --verify
```

### 2. Build the Docker Image

```bash
# Patches-only image (mount _fitq_C.so at runtime via VLLM_DSV41_FITQ_EXT)
docker build -t vllm-dsv41-fitq:0.35.0-sm80 .
```

### 3. Serve on `2× 80 GiB` SM80 (`TP=2`, DSpark ON + 8 GiB Host RAM KV Offload)

```bash
docker run --rm --gpus '"device=0,1"' \
  --ipc=host --shm-size=16g \
  -p 8000:8000 \
  -v "$(realpath "$MODEL_DIR"):/models/dsv41-f2-fitq:ro" \
  -v /path/to/_fitq_C.so:/opt/ext/_fitq_C.so:ro \
  -e MODEL_DIR=/models/dsv41-f2-fitq \
  -e VLLM_DSV41_FITQ_EXT=/opt/ext/_fitq_C.so \
  -e ENABLE_DSPARK=1 \
  -e KV_OFFLOAD_GIB=8 \
  vllm-dsv41-fitq:0.35.0-sm80
```

Set `ENABLE_DSPARK=0` for maximum GPU KV cache (`~4.28M` tokens vs `~544K` tokens with DSpark ON `k=5`; host RAM offload adds `~9.25M` tokens per `8 GiB`).

---

## Standalone Venv Install (Without Docker)

```bash
# Inside an existing vLLM 0.35.0 environment (tested with torch 2.14.0+cu132, triton 3.8.0)
ENV_DIR=/path/to/vllm035_venv ./patches/setup-patches.sh

# Optional: build _fitq_C.so directly into the patched vLLM package
/path/to/vllm035_venv/bin/python scripts/build_fitq_ext.py \
  --src /path/to/fitq_csrc \
  --out /path/to/vllm035_venv/lib/python3.12/site-packages/vllm/models/deepseek_v41/nvidia/_fitq_C.so \
  --arch 8.0

# Run CPU-only unit tests (set DSV41_TEST_CKPT=/path/to/ckpt to also run real Engram I/O probe)
CUDA_VISIBLE_DEVICES="" /path/to/vllm035_venv/bin/python patches/test_patches_cpu.py
```

---

## Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `VLLM_DSV41_SM80_MXFP8_MODE` | `marlin` (in Docker) / `stock` (in code) | `marlin`: BF16 only on `wo_a`, Marlin W8A16 FP8 on all other dense MXFP8 linears (`-8.5 GiB/GPU`). `bf16`: disables `pack_for_gemv()`. |
| `VLLM_DSV41_FITQ_EXT` | *(next to `fitq_moe.py`)* | Explicit path to `_fitq_C.so`. |
| `VLLM_DSV41_ALLOW_PCIE_P2P` | `0` | Set `1` to enable SM80 CuTe DSL Lamport `AmpereAllReduce` over PCIe P2P when `ca_comm` is active. |
| `VLLM_DSV41_ENGRAM_IO_THREADS` | `0` | Thread count for parallel `os.preadv` on disk-offloaded Engram (`0` = single-threaded `fadvise` + `preadv`, fastest on NVMe). |
| `ENABLE_DSPARK` | `1` | Toggle bundled 3-layer DSpark speculative decoding (`num_speculative_tokens=5`). |
| `KV_OFFLOAD_GIB` | `8` | Native vLLM `CPUOffloadingSpec` host RAM KV offload size in GiB (`0` disables). |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

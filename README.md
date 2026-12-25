# vllm-dsv41-fitq

Idempotent **vLLM 0.35.0** patches, offline `TP=2` `O_DIRECT` prepacker, **SM80 Trellis CUDA kernel optimizer**, and Docker recipe for serving pruned + hybrid **MXFP4 / FITQ 1.0 (`t3`, 3.0 bpw)** `DeepSeek-V4.1-Flash` checkpoints (**V2** & **F2**) with **Disk-Offloaded Engram**, **DSpark (`k=5`)**, **Sleep Mode Level 2**, and **Text / Vision 262K** on **`2× 80 GiB` NVIDIA Ampere (`sm_80`)** GPUs.

> **Hardware verification scope:** Verified end-to-end on **`2× NVIDIA CMP 170HX 80 GiB` (`sm_80`, `126 SM + 108 SM` asymmetric pair, `TP=2`, PCIe Gen4 ×8)**. `FitqTP2MoEMethod` supports `TP ∈ {1, 2, 4}` tile slicing (`I_local` divisible by `rot_out=128`), and `A100 80 GiB` (`sm_80`) shares the same architecture; Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and other TP layouts are **not yet hardware-verified**.

---

## What's New (V2 + SM80 Trellis Kernel Opt + O_DIRECT Prepack + Sleep Mode L2)

1. **SM80 Trellis CUDA Kernel Optimizer (`scripts/patch_fitq_csrc.py`)** — Clean Apache-2.0 build-time patcher for a locally supplied `fitq_csrc/moe_fused.cu` (zero upstream code redistributed). Eliminates the `108 SM` asymmetric decode bottleneck (`M=1: -52.9% / -39.9%`, `M=6: -24.8%` on GPU 1) with **0 SM-count hardcoding, 0 `atomicAdd`, 0 `memset`, 0 extra VRAM, CUDA Graph `cg_diff=0.0`**.
2. **Offline `TP=2` Prepacker + `O_DIRECT` Fast Loader (`scripts/prepack_fitq_tp2.py` + `patches/dsv41_fitq_moe.py`)** — Converts unsharded `fitq_t3/layer_??.bin` into 4096-byte-aligned per-rank contiguous pools (`fitq_t3/prepacked_tp2/rank{0,1}.bin`) and streams them straight into VRAM via `O_DIRECT` + 2×32 MiB pinned double buffers + async H2D, cutting cold FITQ load from **`~100s` to `16–17s`** (`~7.3 GB/s` aggregate NVMe saturation).
3. **Patch `#14`: Sleep Mode Level 2 & Deferred FITQ Materialization** — Adds deferrable `CuMemAllocator` tag `"fitq"` (`0 B` CPU weight backup on sleep, in-place `data_ptr()`-preserving `O_DIRECT` reload on wake: **Sleep `1.2s` → `~1.7 GiB`, Wake `~23s`, `0 MiB` leak**), splits target vs draft `weights` MemPools to reclaim `~7 GiB` of freed PWAL segments before FITQ pool materialization (`-6 GiB` cold-boot peak), and guards `Mxfp4MoEMethod._setup_kernel` against `+500 MiB/cycle` reload leaks.
4. **Text & Vision 262K Serving (`ENABLE_VISION=0|1`)** — Supports both Text-only (`545K` GPU KV = `2.08× 262K`) and full Vision (`285K` GPU KV = `1.09× 262K`, Vision DSpark `76.8%` / `4.84 tok/step`) on `2× 80 GiB`.

---

## What the Patches Add (`vLLM 0.35.0`)

`patches/apply_patches.py` applies **14** anchored, idempotent edits (backing up `.orig` files and AST-checking every modified module):

1. **Zero-mmap Disk-Offloaded Engram (`#1–#6`)** — Streams the two `~95 GiB` FP8 Engram tables (`layers.1`, `layers.14`) directly from NVMe via `posix_fadvise(WILLNEED)` + `os.preadv` (`0 B` host RAM table, CUDA-graph safe).
2. **SM80 Dense MXFP8 VRAM Diet (`#7`)** — `VLLM_DSV41_SM80_MXFP8_MODE=marlin` keeps BF16 only on `wo_a` and runs Marlin W8A16 FP8 on all other dense MXFP8 linears, saving `~8.5 GiB/GPU`.
3. **Ampere TP Communication & Asymmetric SM Guard (`#8–#9`)** — Optional `VLLM_DSV41_ALLOW_PCIE_P2P=1` gate and TP-minimum CTA sync for cards with asymmetric SM counts.
4. **Non-Uniform Per-Layer Routed Experts (`#5`, `#10`)** — Reads `n_routed_experts_per_layer` (`K_l`) from `config.json` and widens the Triton `_dsv4_topk_kernel` guard.
5. **Output-Only Sliding-Window `repeat_last_n` (`#11`)** — Applies `repetition_penalty` only to the last `N` generated output tokens without penalizing prompt UUIDs/numbers (`0` disables, `-1`/omitted keeps stock vLLM behavior).
6. **FITQ 1.0 Hybrid 2-Bucket MoE + `O_DIRECT` Prepack Loader (`#12`)** — Adds `FitqTP2MoEMethod` (pure Cold FITQ `t3`) and `FitqHybrid2BucketMoEMethod` (Hot MXFP4 via Marlin + Cold FITQ `t3` via `_fitq_C.fitq_moe_fused`, INT8 `A8` activations, native `-1` index skipping, zero host sync, shared GPU workspace, CUDA Graph bit-exact, auto-detects `prepacked_tp2/` with `O_DIRECT` double-buffered H2D and proper CUDA stream synchronization).
7. **DSpark Startup VRAM Fix (`#13`)** — Skips throwaway duplicate `VocabParallelEmbedding` / `ParallelLMHead` allocations during draft init (`-1.23 GiB/GPU` transient peak).
8. **Sleep Mode Level 2 & Deferred FITQ Pool Load (`#14`)** — Registers `"fitq"` in `DEFERRABLE_TAGS`, trims freed target PWAL segments before FITQ materialization, reloads FITQ pools in place on wake (`reload_all_fitq_pools_inplace`), and prevents `Mxfp4MoEMethod` reload leaks.

---

## Native Extension (`_fitq_C.so`) & SM80 Trellis Kernel Optimization

Cold FITQ `t3` layers dispatch to the native PyTorch CUDA extension `_fitq_C.so` (exposing `torch.ops._fitq_C.fitq_moe_fused` and `fitq_moe_workspace_size`).

**`_fitq_C.so` and upstream `fitq_csrc/` are intentionally NOT vendored in this repository** to keep this repo 100% clean Apache-2.0. Instead, **`scripts/patch_fitq_csrc.py`** ships our own Apache-2.0 build-time patcher that `scripts/build_fitq_ext.py` applies automatically to a temporary copy of your locally supplied `fitq_csrc/moe_fused.cu` (never modifying your source tree):

### Three Trellis Optimizations (`scripts/patch_fitq_csrc.py`)

* **`moe_combine_vec8_kernel`:** 1-warp 32-thread `uint4` (8× BF16) vectorized combine (`grid=(ceil(D/256), M)`), `0.000000` bit-exact vs stock; GPU 1 combine drops **`39.6 → 5.4 μs`** (`7.3×` faster).
* **`moe_smallm_n128_t3_kernel_impl` pipelined `chunk=8` tail:** Keeps the full-warp 32/32-lane `chunk=16` main loop and overlaps an 8-tile `cp.async` tail strictly for `tiles_k % 16 == 8` (hit on every DeepSeek-V4.1 `down` projection at `I_loc=1152 → tiles_k=72`), plus early exit before index precompute.
* **Deterministic 2-way `Split-K` on `gate_up` (`FITQ_T3_GU_SPLIT2_MAX_A=192`):** Writes FP32 partials `y_0`/`y_1` side-by-side into already-allocated `stage_i32` (`4*I <= max(2*I, D)`) and fuses reduction + SwiGLU + Hadamard + A8 quant in `moe_swiglu_had_quant_split2_kernel` (`relL2 <= 0.0009` vs stock, `0.000000` at `M=1` and `M>=48`; **0 `atomicAdd`, 0 `memset`, 0 extra VRAM, CUDA Graph `cg_diff=0.0`**).

### Dual-GPU Microbenchmark (`2× CMP 170HX`, `I_loc=1152`, `D=5120`, `top_k=6`)

| GPU | SMs | `M=1` | `M=6` (DSpark `k=5`) | `M=12` (`c=2`) | `M=24` (`c=4`) | `M=48` |
|---|---:|---:|---:|---:|---:|---:|
| **GPU 0** | `126` | `168.5 → 79.4 μs` (**`-52.9%`**) | `233.1 → 184.1 μs` (**`-21.0%`**) | `397.3 → 302.8 μs` (**`-23.8%`**) | `597.4 → 549.8 μs` (**`-8.0%`**) | `996.3 → 951.6 μs` (`-4.5%`) |
| **GPU 1** *(TP=2 bottleneck)* | `108` | `132.5 → 79.6 μs` (**`-39.9%`**) | `242.3 → 182.2 μs` (**`-24.8%`**, asymmetry eliminated) | `428.2 → 338.6 μs` (**`-20.9%`**) | `676.7 → 611.2 μs` (**`-9.7%`**) | `957.3 → 904.2 μs` (`-5.5%`) |

### Supplying or Building `_fitq_C.so`

1. **Build-time compilation with automatic Trellis optimization (recommended):** Place a locally obtained `fitq_csrc/` source directory (`module.cpp`, `engram_fetch.cpp`, `dequant.cu`, `gemm_a8.cu`, `gemv_a8.cu`, `had_quant.cu`, `lookup.cu`, `moe_fused.cu`, headers) into the build context and pass `--build-arg BUILD_FITQ_EXT=1`:
   ```bash
   docker build \
     --build-arg BUILD_FITQ_EXT=1 \
     --build-arg APPLY_TRELLIS_OPT=1 \
     --build-arg TORCH_CUDA_ARCH_LIST=8.0 \
     -t vllm-dsv41-fitq:0.35.0-sm80 .
   ```
   Pass `--build-arg APPLY_TRELLIS_OPT=0` (or `--no-trellis-opt` to `scripts/build_fitq_ext.py`) to build stock `moe_fused.cu`.
2. **Runtime mount:** Mount a prebuilt `_fitq_C.so` matching your image's PyTorch/CUDA ABI and set `-e VLLM_DSV41_FITQ_EXT=/opt/ext/_fitq_C.so`.

---

## Quick Start (Docker)

### 1. Download V2 Checkpoint + Official Engram Shards + Optional `TP=2` Prepack

```bash
MODEL_DIR=./DeepSeek-V4.1-Flash-1214-UNCENSORED-V2-FITQ-t3

# 1. Download the 143.64 GiB hybrid checkpoint (unsharded TP-agnostic fitq_t3/)
hf download Modcall/DeepSeek-V4.1-Flash-1214-UNCENSORED-V2-FITQ-t3 --local-dir "$MODEL_DIR"

# 2. Fetch the two unchanged official Engram shards (~190 GiB) — or use --from-local <OFFICIAL_1214_DIR>
./scripts/fetch_engram.sh "$MODEL_DIR" --verify

# 3. (Recommended for TP=2) Prepack fitq_t3/ for 6x faster O_DIRECT cold load (100s -> 17s)
python3 ./scripts/prepack_fitq_tp2.py \
  --model-dir "$MODEL_DIR" \
  --tp-size 2
# Once verified, you may delete unprepacked $MODEL_DIR/fitq_t3/layer_*.bin to save ~116 GiB NVMe
# (keep fitq_t3/manifest.json, fitq_t3/signs.bin, and fitq_t3/prepacked_tp2/).
```

### 2. Serve on `2× 80 GiB` SM80 (`TP=2`, DSpark ON + 8 GiB Host RAM KV Offload)

```bash
# Text-only 262K (GPU KV: 545K tok = 2.08x 262K + 9.25M host RAM KV)
docker run --rm --gpus '"device=0,1"' \
  --ipc=host --shm-size=16g \
  -p 8000:8000 \
  -v "$(realpath "$MODEL_DIR"):/models/dsv41-v2-fitq:ro" \
  -v /path/to/_fitq_C.so:/opt/ext/_fitq_C.so:ro \
  -e MODEL_DIR=/models/dsv41-v2-fitq \
  -e VLLM_DSV41_FITQ_EXT=/opt/ext/_fitq_C.so \
  -e ENABLE_DSPARK=1 \
  -e ENABLE_VISION=0 \
  -e ENABLE_SLEEP_MODE=1 \
  -e KV_OFFLOAD_GIB=8 \
  vllm-dsv41-fitq:0.35.0-sm80
```

Set `ENABLE_VISION=1` for Vision 262K (`GPU_MEM_UTIL=0.99`, `VLLM_ENABLE_STARTUP_PLAN=0`, GPU KV `285K` tok = `1.09× 262K`).

---

## Standalone Venv Install (Without Docker)

```bash
# Inside an existing vLLM 0.35.0 environment (tested with torch 2.14.0+cu132, triton 3.8.0)
ENV_DIR=/path/to/vllm035_venv ./patches/setup-patches.sh

# Build optimized _fitq_C.so directly into the patched vLLM package (applies patch_fitq_csrc.py)
/path/to/vllm035_venv/bin/python scripts/build_fitq_ext.py \
  --src /path/to/fitq_csrc \
  --out /path/to/vllm035_venv/lib/python3.12/site-packages/vllm/models/deepseek_v41/nvidia/_fitq_C.so \
  --arch 8.0

# Run CPU-only unit tests (includes FITQ prepack bit-exact parity & Sleep L2 in-place reload)
CUDA_VISIBLE_DEVICES="" /path/to/vllm035_venv/bin/python patches/test_patches_cpu.py
```

---

## Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `VLLM_DSV41_SM80_MXFP8_MODE` | `marlin` (Docker) / `stock` (code) | `marlin`: BF16 only on `wo_a`, Marlin W8A16 FP8 on all other dense MXFP8 linears (`-8.5 GiB/GPU`). |
| `VLLM_DSV41_FITQ_EXT` | *(next to `fitq_moe.py`)* | Explicit path to `_fitq_C.so`. |
| `VLLM_DSV41_FITQ_PREPACK` | `1` | Auto-detect `fitq_t3/prepacked_tp{N}/` (`0` forces legacy `layer_??.bin` loader). |
| `VLLM_DSV41_FITQ_DIRECT` | `1` | Use `O_DIRECT` + 2×32 MiB pinned double-buffered async H2D (`0` uses buffered I/O). |
| `VLLM_DSV41_FITQ_IO_THREADS` | `2` | Background I/O reader threads for `O_DIRECT` prepack streaming. |
| `FITQ_T3_GU_SPLIT2_MAX_A` | `192` | Max routed assignments (`A = M * top_k`) using deterministic 2-way Split-K on `gate_up` (`0` disables). |
| `VLLM_DSV41_ALLOW_PCIE_P2P` | `0` | Set `1` to enable SM80 CuTe DSL Lamport `AmpereAllReduce` over PCIe P2P when `ca_comm` is active. |
| `VLLM_DSV41_ENGRAM_IO_THREADS` | `0` | Thread count for parallel `os.preadv` on disk-offloaded Engram (`0` = single-threaded `fadvise` + `preadv`). |
| `ENABLE_VISION` | `0` | Set `1` to enable Vision encoder (omits `--language-model-only`, defaults `GPU_MEM_UTIL=0.99`). |
| `ENABLE_DSPARK` | `1` | Toggle bundled 3-layer DSpark speculative decoding (`num_speculative_tokens=5`). |
| `ENABLE_SLEEP_MODE` | `0` | Set `1` to enable Sleep Mode Level 2 (`0 B` weight CPU backup, in-place `O_DIRECT` wake). |
| `KV_OFFLOAD_GIB` | `8` | Native vLLM `CPUOffloadingSpec` host RAM KV offload size in GiB (`0` disables). |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

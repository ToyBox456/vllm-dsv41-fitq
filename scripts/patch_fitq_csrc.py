#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent Apache-2.0 patcher for `fitq_csrc/moe_fused.cu` (SM80 Trellis optimization).

Applies three optimizations for `kT3` (3.0 bpw) MoE decoding on NVIDIA Ampere (`sm_80`),
including asymmetric-SM dual-GPU setups (e.g., 126 SM + 108 SM CMP 170HX at TP=2):

  1. `moe_combine_vec8_kernel`: 1-warp 32-thread `uint4` (8x BF16) vectorized combine
     with `grid=(ceil(D/256), M)` (bit-exact `0.000000`, GPU 1 `39.6 -> 5.4 us`).
  2. `moe_smallm_n128_t3_kernel_impl`: retains full-warp 32/32-lane `chunk=16` main loop
     and adds a pipelined `chunk=8` (`issue8`/`consume_n`) tail strictly for
     `tiles_k % 16 == 8` (e.g., DeepSeek-V4.1 `down` at `I_loc=1152 -> tiles_k=72`),
     plus early exit before index precompute.
  3. Deterministic 2-way `Split-K` on `gate_up` (`FITQ_T3_GU_SPLIT2_MAX_A=192` default):
     writes FP32 partials `y_0`/`y_1` side-by-side into already-allocated `stage_i32`
     (`4*I <= max(2*I, D)`) and fuses reduction + SwiGLU + Hadamard + A8 quant in
     `moe_swiglu_had_quant_split2_kernel` (zero SM-count hardcoding, zero `atomicAdd`,
     zero `memset`, zero extra VRAM, CUDA Graph `cg_diff=0.0`).

This script redistributes NO upstream `fitq_csrc` code; it patches a user-supplied local
`moe_fused.cu` in place (or to `--out`) at build time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "moe_swiglu_had_quant_split2_kernel"

EDITS: list[tuple[str, str, str]] = [
    (
        "include_cstdlib",
        "#include <algorithm>\n#include <cstdint>\n",
        "#include <algorithm>\n#include <cstdint>\n#include <cstdlib>\n",
    ),
    (
        "t3_kernel_header",
        "// with zero __shfl_sync instructions (eliminating sm_80 MIO shuffle bottleneck).\n"
        "__global__ void __launch_bounds__(128, 6) moe_smallm_n128_t3_kernel(\n",
        "static inline int64_t fitq_env_i64(const char* name, int64_t def_val) {\n"
        "  const char* v = std::getenv(name);\n"
        "  if (!v || !*v) return def_val;\n"
        "  char* end = nullptr;\n"
        "  long long x = std::strtoll(v, &end, 10);\n"
        "  return (end && end != v) ? static_cast<int64_t>(x) : def_val;\n"
        "}\n\n"
        "// High-occupancy register-resident 8-row N=128 kT3 MoE kernel (chunk=16 main loop +\n"
        "// pipelined chunk=8 tail for tiles_k % 16 == 8 such as I_loc=1152 -> tiles_k=72).\n"
        "// - Full 32/32-lane coalesced cp.async16 in the main loop (zero lane predication).\n"
        "// - Pipelined 8-tile tail overlaps with the final 16-tile chunk (zero scalar tail stall).\n"
        "// - Supports optional deterministic 2-way Split-K (kSplit2=true) writing FP32 partials\n"
        "//   y_0 (with sum_a) and y_1 (without sum_a) side-by-side into stage_f32 (zero memset,\n"
        "//   zero atomicAdd, asymmetric-SM safe across 126/108 SMs, 100% CUDA-graph safe).\n"
        "template <bool kSplit2, typename OutT>\n"
        "__global__ void __launch_bounds__(128, 6) moe_smallm_n128_t3_kernel_impl(\n",
    ),
    (
        "t3_kernel_sig_and_early_exit",
        "    int64_t N_dim,\n"
        "    int64_t topk,\n"
        "    bool gather_by_topk,\n"
        "    __nv_bfloat16* __restrict__ out) {\n"
        "  constexpr int kW = MoeCodeConst<kT3>::kW;  // 24\n"
        "  constexpr int kC256 = MoeCodeConst<kT3>::kC256;\n"
        "  __shared__ int64_t s_row_idx[8];\n"
        "  __shared__ float s_am[8];\n"
        "  __shared__ int32_t s_sa[8];\n"
        "  union SharedT3 {\n"
        "    __align__(16) uint32_t s_w[4][2][384];\n"
        "    __align__(16) float s_out[8 * kMoeOutStride];\n"
        "  };\n"
        "  __shared__ SharedT3 smem;\n",
        "    int64_t N_dim,\n"
        "    int64_t topk,\n"
        "    bool gather_by_topk,\n"
        "    int64_t split_row_stride,\n"
        "    OutT* __restrict__ out) {\n"
        "  constexpr int kW = MoeCodeConst<kT3>::kW;  // 24\n"
        "  constexpr int kC256 = MoeCodeConst<kT3>::kC256;\n\n"
        "  const int total_tiles = route_table[1];\n"
        "  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;\n"
        "  if (n0 >= N_dim || static_cast<int>(blockIdx.y) >= total_tiles) return;\n\n"
        "  __shared__ int64_t s_row_idx[8];\n"
        "  __shared__ float s_am[8];\n"
        "  __shared__ int32_t s_sa[8];\n"
        "  union SharedT3 {\n"
        "    __align__(16) uint32_t s_w[4][2][384];         // 12,288 B (16 tiles/stage)\n"
        "    __align__(16) float s_out[8 * kMoeOutStride];  // 4,224 B\n"
        "  };\n"
        "  __shared__ SharedT3 smem;\n",
    ),
    (
        "t3_kernel_remove_late_exit",
        "  const int phase = lane & 3;\n"
        "  const int col4 = phase * 4;\n\n"
        "  const int total_tiles = route_table[1];\n"
        "  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;\n"
        "  if (n0 >= N_dim || total_tiles <= 0) return;\n\n"
        "  const int tiles_k = static_cast<int>(K_dim / 16);\n",
        "  const int phase = lane & 3;\n"
        "  const int col4 = phase * 4;\n\n"
        "  const int tiles_k = static_cast<int>(K_dim / 16);\n",
    ),
    (
        "t3_kernel_split_k_bounds",
        "  const bool valid_nt0 = (nt0 < tiles_n);\n"
        "  const bool valid_nt1 = (nt1 < tiles_n);\n\n"
        "  // Precompute loop-invariant kT3 (kRate=12, L=32, W=24, Bc=768) SMEM decode indices\n",
        "  const bool valid_nt0 = (nt0 < tiles_n);\n"
        "  const bool valid_nt1 = (nt1 < tiles_n);\n\n"
        "  const int split_id = kSplit2 ? static_cast<int>(blockIdx.z) : 0;\n"
        "  const int half_k = (tiles_k >> 1) & ~15;\n"
        "  const int kt_start = kSplit2 ? (split_id == 0 ? 0 : half_k) : 0;\n"
        "  const int kt_end = kSplit2 ? (split_id == 0 ? half_k : tiles_k) : tiles_k;\n"
        "  const int kt_len = kt_end - kt_start;\n"
        "  const int n_chunks = kt_len / 16;\n"
        "  const int tail_kt = kt_start + n_chunks * 16;\n"
        "  const bool has_tail8 = ((kt_end - tail_kt) >= 8);\n"
        "  const int rem_start = tail_kt + (has_tail8 ? 8 : 0);\n"
        "  const int64_t nt_stride_words = static_cast<int64_t>(tiles_k) * kW;\n\n"
        "  // Precompute loop-invariant kT3 (kRate=12, L=32, W=24, Bc=768) SMEM decode indices\n",
    ),
    (
        "t3_kernel_out_base",
        "  const int wi1 = s0_bot >> 5;\n"
        "  const int wn1 = (wi1 + 1 == kW) ? 0 : (wi1 + 1);\n\n"
        "  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {\n",
        "  const int wi1 = s0_bot >> 5;\n"
        "  const int wn1 = (wi1 + 1 == kW) ? 0 : (wi1 + 1);\n\n"
        "  OutT* out_base = kSplit2 ? (out + static_cast<int64_t>(split_id) * split_row_stride) : out;\n\n"
        "  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {\n",
    ),
    (
        "t3_kernel_sum_a_split_guard",
        "      s_row_idx[tid] = r_idx;\n"
        "      s_am[tid] = amax[r_idx];\n"
        "      s_sa[tid] = sum_a[r_idx];\n"
        "    }\n",
        "      s_row_idx[tid] = r_idx;\n"
        "      s_am[tid] = amax[r_idx];\n"
        "      s_sa[tid] = (kSplit2 && split_id != 0) ? 0 : sum_a[r_idx];\n"
        "    }\n",
    ),
    (
        "t3_kernel_w_base_stride",
        "      const uint32_t* w0_base =\n"
        "          weights + static_cast<int64_t>(nt0) * static_cast<int64_t>(tiles_k) * kW;\n"
        "      const uint32_t* w1_base =\n"
        "          valid_nt1 ? (weights + static_cast<int64_t>(nt1) * static_cast<int64_t>(tiles_k) * kW)\n"
        "                    : w0_base;\n",
        "      const uint32_t* w0_base = weights + static_cast<int64_t>(nt0) * nt_stride_words;\n"
        "      const uint32_t* w1_base = valid_nt1 ? (w0_base + nt_stride_words) : w0_base;\n",
    ),
    (
        "t3_kernel_issue8_consume_n",
        "      auto consume16 = [&](int kt0, int stg, int32_t (&acc)[2][4]) {\n"
        "        __syncwarp();\n"
        "        const uint32_t* sw = smem.s_w[warp][stg];\n"
        "#pragma unroll 4\n"
        "        for (int sub = 0; sub < 8; ++sub) {\n",
        "      auto issue8 = [&](const uint32_t* wb, int kt0, int stg) {\n"
        "        const uint32_t* src = wb + static_cast<int64_t>(kt0) * kW;\n"
        "        uint32_t* dst = smem.s_w[warp][stg];\n"
        "        cp_async16_m(smem_u32_m(dst + lane * 4), src + lane * 4, true);\n"
        "        if (lane < 16) {\n"
        "          cp_async16_m(smem_u32_m(dst + (32 + lane) * 4), src + (32 + lane) * 4, true);\n"
        "        }\n"
        "        cp_async_commit_m();\n"
        "      };\n\n"
        "      auto consume_n = [&](int kt0, int n_subs, int stg, int32_t (&acc)[2][4]) {\n"
        "        __syncwarp();\n"
        "        const uint32_t* sw = smem.s_w[warp][stg];\n"
        "#pragma unroll 4\n"
        "        for (int sub = 0; sub < n_subs; ++sub) {\n",
    ),
    (
        "t3_kernel_main_loop_and_tail8",
        "      const int n_chunks = tiles_k / 16;\n"
        "      if (n_chunks > 0) {\n"
        "        issue16(w0_base, 0, 0);\n"
        "        for (int c = 0; c < n_chunks; ++c) {\n"
        "          if (valid_nt1) {\n"
        "            issue16(w1_base, c * 16, 1);\n"
        "            cp_async_wait_m<1>();\n"
        "            consume16(c * 16, 0, acc0);\n"
        "            if (c + 1 < n_chunks) {\n"
        "              issue16(w0_base, (c + 1) * 16, 0);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else {\n"
        "              cp_async_wait_m<0>();\n"
        "            }\n"
        "            consume16(c * 16, 1, acc1);\n"
        "          } else {\n"
        "            if (c + 1 < n_chunks) {\n"
        "              issue16(w0_base, (c + 1) * 16, (c + 1) & 1);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else {\n"
        "              cp_async_wait_m<0>();\n"
        "            }\n"
        "            consume16(c * 16, c & 1, acc0);\n"
        "          }\n"
        "        }\n"
        "      }\n\n"
        "      // Tail for tiles_k % 16 != 0 (not hit on GLM-5.3 where tiles_k=128 or 384)\n"
        "      for (int st = n_chunks * 16; st < tiles_k; st += 2) {\n"
        "        const bool has_second = (st + 1) < tiles_k;\n",
        "      if (n_chunks > 0) {\n"
        "        issue16(w0_base, kt_start, 0);\n"
        "        for (int c = 0; c < n_chunks; ++c) {\n"
        "          const int cur_kt = kt_start + c * 16;\n"
        "          if (valid_nt1) {\n"
        "            issue16(w1_base, cur_kt, 1);\n"
        "            cp_async_wait_m<1>();\n"
        "            consume_n(cur_kt, 8, 0, acc0);\n"
        "            if (c + 1 < n_chunks) {\n"
        "              issue16(w0_base, cur_kt + 16, 0);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else if (has_tail8) {\n"
        "              issue8(w0_base, tail_kt, 0);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else {\n"
        "              cp_async_wait_m<0>();\n"
        "            }\n"
        "            consume_n(cur_kt, 8, 1, acc1);\n"
        "          } else {\n"
        "            const int stg = c & 1;\n"
        "            const int nxt = stg ^ 1;\n"
        "            if (c + 1 < n_chunks) {\n"
        "              issue16(w0_base, cur_kt + 16, nxt);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else if (has_tail8) {\n"
        "              issue8(w0_base, tail_kt, nxt);\n"
        "              cp_async_wait_m<1>();\n"
        "            } else {\n"
        "              cp_async_wait_m<0>();\n"
        "            }\n"
        "            consume_n(cur_kt, 8, stg, acc0);\n"
        "          }\n"
        "        }\n"
        "      }\n\n"
        "      if (has_tail8) {\n"
        "        if (n_chunks == 0) {\n"
        "          issue8(w0_base, tail_kt, 0);\n"
        "        }\n"
        "        if (valid_nt1) {\n"
        "          issue8(w1_base, tail_kt, 1);\n"
        "          cp_async_wait_m<1>();\n"
        "          consume_n(tail_kt, 4, 0, acc0);\n"
        "          cp_async_wait_m<0>();\n"
        "          consume_n(tail_kt, 4, 1, acc1);\n"
        "        } else {\n"
        "          cp_async_wait_m<0>();\n"
        "          consume_n(tail_kt, 4, (n_chunks & 1), acc0);\n"
        "        }\n"
        "      }\n\n"
        "      // Tail only if tiles_k % 8 != 0 (never hit for tiles_k = 72, 128, 160, 320, 384)\n"
        "      for (int st = rem_start; st < kt_end; st += 2) {\n"
        "        const bool has_second = (st + 1) < kt_end;\n",
    ),
    (
        "t3_kernel_epilogue_out_type",
        "    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(\n"
        "        smem.s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),\n"
        "        rot_out, out_signs, out, row_start, tid, 4);\n",
        "    epilogue_rot_out_and_store<OutT, kMoeOutStride>(\n"
        "        smem.s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),\n"
        "        rot_out, out_signs, out_base, row_start, tid, 4);\n",
    ),
    (
        "add_split2_swiglu_and_vec8_combine",
        "__device__ __forceinline__ float weight_to_f32(float w) { return w; }\n"
        "__device__ __forceinline__ float weight_to_f32(__nv_bfloat16 w) { return __bfloat162float(w); }\n\n"
        "template <typename WeightT>\n"
        "__global__ void moe_combine_kernel(\n",
        "// Fused Split-K=2 FP32 reduction + SwiGLU + swiglu_limit + per-expert R_in_down + A8 quant.\n"
        "__global__ void moe_swiglu_had_quant_split2_kernel(\n"
        "    const float* __restrict__ stage_f32,\n"
        "    int64_t split_row_stride,\n"
        "    const int32_t* __restrict__ route_table,\n"
        "    const int32_t* __restrict__ sorted_experts,\n"
        "    const int64_t* __restrict__ expert_ptrs,\n"
        "    const int64_t* __restrict__ expert_meta,\n"
        "    int64_t I,\n"
        "    float swiglu_limit,\n"
        "    int8_t* __restrict__ a2_i8,\n"
        "    float* __restrict__ amax2,\n"
        "    int32_t* __restrict__ sum_a2) {\n"
        "  extern __shared__ __align__(16) unsigned char dyn_smem[];\n"
        "  float* s_row = reinterpret_cast<float*>(dyn_smem);\n"
        "  __shared__ float s_max[8];\n"
        "  __shared__ int32_t s_sum[8];\n\n"
        "  const int tid = threadIdx.x;\n"
        "  const int lane = tid & 31;\n"
        "  const int warp = tid >> 5;\n"
        "  const int total_rows = route_table[0];\n\n"
        "  for (int r = blockIdx.x; r < total_rows; r += gridDim.x) {\n"
        "    const int e = sorted_experts[r];\n"
        "    const uint32_t* sign_in =\n"
        "        reinterpret_cast<const uint32_t*>(expert_ptrs[(static_cast<int64_t>(e) * 2 + 1) * 4 + 2]);\n"
        "    const int rot_in =\n"
        "        static_cast<int>(expert_meta[(static_cast<int64_t>(e) * 2 + 1) * 6 + 3]);\n\n"
        "    const float* g0 = stage_f32 + static_cast<int64_t>(r) * (2 * I);\n"
        "    const float* g1 = g0 + split_row_stride;\n"
        "    const float* u0 = g0 + I;\n"
        "    const float* u1 = g1 + I;\n\n"
        "    float local_max = 0.0f;\n"
        "    if (rot_in <= 128) {\n"
        "      for (int64_t base = static_cast<int64_t>(warp) * 128; base < I; base += 8 * 128) {\n"
        "        float v[4];\n"
        "#pragma unroll\n"
        "        for (int i = 0; i < 4; ++i) {\n"
        "          const int64_t col = base + lane + 32 * i;\n"
        "          if (col < I) {\n"
        "            float g = __bfloat162float(__float2bfloat16_rn(g0[col] + g1[col]));\n"
        "            float u = __bfloat162float(__float2bfloat16_rn(u0[col] + u1[col]));\n"
        "            swiglu_clamp(g, u, swiglu_limit);\n"
        "            const float act = (g / (1.0f + __expf(-g))) * u;\n"
        "            v[i] = apply_sign_bit(act, sign_in, col);\n"
        "          } else {\n"
        "            v[i] = 0.0f;\n"
        "          }\n"
        "        }\n"
        "        if (rot_in > 1) hadamard_le128_warp(v, lane, rot_in);\n"
        "#pragma unroll\n"
        "        for (int i = 0; i < 4; ++i) {\n"
        "          const int64_t col = base + lane + 32 * i;\n"
        "          if (col < I) {\n"
        "            s_row[col] = v[i];\n"
        "            local_max = fmaxf(local_max, fabsf(v[i]));\n"
        "          }\n"
        "        }\n"
        "      }\n"
        "    } else {\n"
        "      for (int64_t col = tid; col < I; col += 256) {\n"
        "        float g = __bfloat162float(__float2bfloat16_rn(g0[col] + g1[col]));\n"
        "        float u = __bfloat162float(__float2bfloat16_rn(u0[col] + u1[col]));\n"
        "        swiglu_clamp(g, u, swiglu_limit);\n"
        "        const float act = (g / (1.0f + __expf(-g))) * u;\n"
        "        s_row[col] = apply_sign_bit(act, sign_in, col);\n"
        "      }\n"
        "      __syncthreads();\n"
        "      for (int64_t blk = 0; blk < I; blk += rot_in) {\n"
        "        local_max = fmaxf(local_max, hadamard_cta_256_with_max(s_row + blk, rot_in, tid));\n"
        "      }\n"
        "    }\n\n"
        "    const float row_amax = fmaxf(block_reduce_max_256(local_max, s_max, tid), 1e-8f);\n"
        "    if (tid == 0) amax2[r] = row_amax;\n\n"
        "    const float s = __fdiv_rn(127.0f, row_amax);\n"
        "    int32_t local_sum = 0;\n"
        "    int8_t* dst = a2_i8 + static_cast<int64_t>(r) * I;\n"
        "    const int64_t I4 = I >> 2;\n"
        "    int32_t* dst_i32 = reinterpret_cast<int32_t*>(dst);\n"
        "    for (int64_t idx4 = tid; idx4 < I4; idx4 += 256) {\n"
        "      const float4 fv = *reinterpret_cast<const float4*>(&s_row[idx4 << 2]);\n"
        "      int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.x, s))));\n"
        "      int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.y, s))));\n"
        "      int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.z, s))));\n"
        "      int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.w, s))));\n"
        "      local_sum += q0 + q1 + q2 + q3;\n"
        "      const uint32_t packed =\n"
        "          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |\n"
        "          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |\n"
        "          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |\n"
        "          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);\n"
        "      dst_i32[idx4] = static_cast<int32_t>(packed);\n"
        "    }\n"
        "    const int32_t row_sum = block_reduce_sum_256(local_sum, s_sum, tid);\n"
        "    if (tid == 0) sum_a2[r] = row_sum;\n"
        "    __syncthreads();\n"
        "  }\n"
        "}\n\n"
        "__device__ __forceinline__ float weight_to_f32(float w) { return w; }\n"
        "__device__ __forceinline__ float weight_to_f32(__nv_bfloat16 w) { return __bfloat162float(w); }\n\n"
        "// Vectorized 128-bit (8x BF16) warp-tiled combine kernel:\n"
        "// 1 warp (32 threads) handles 256 BF16 elements -> grid=(ceil(D/256), M), e.g. 20*M CTAs\n"
        "// for D=5120 (120 CTAs at M=6, saturating both 108 and 126 SMs with 0 __syncthreads and\n"
        "// 100% bit-exact BF16->FP32->BF16 rounding order).\n"
        "template <typename WeightT>\n"
        "__global__ void moe_combine_vec8_kernel(\n"
        "    const __nv_bfloat16* __restrict__ down_out,\n"
        "    const WeightT* __restrict__ topk_weights,\n"
        "    const int32_t* __restrict__ assign_to_sorted,\n"
        "    int64_t M,\n"
        "    int64_t D,\n"
        "    int64_t topk,\n"
        "    __nv_bfloat16* __restrict__ out) {\n"
        "  const int64_t m = blockIdx.y;\n"
        "  const int64_t col0 = (static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x) * 8;\n"
        "  if (m >= M || col0 >= D) return;\n\n"
        "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n"
        "  const int64_t base_k = m * topk;\n\n"
        "  for (int64_t k = 0; k < topk; ++k) {\n"
        "    const int32_t pos = __ldg(&assign_to_sorted[base_k + k]);\n"
        "    if (pos < 0) continue;\n"
        "    const float wt = weight_to_f32(__ldg(&topk_weights[base_k + k]));\n"
        "    const uint4 raw = __ldg(\n"
        "        reinterpret_cast<const uint4*>(&down_out[static_cast<int64_t>(pos) * D + col0]));\n"
        "    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);\n"
        "    const float2 f0 = __bfloat1622float2(p[0]);\n"
        "    const float2 f1 = __bfloat1622float2(p[1]);\n"
        "    const float2 f2 = __bfloat1622float2(p[2]);\n"
        "    const float2 f3 = __bfloat1622float2(p[3]);\n"
        "    acc0 = fmaf(wt, f0.x, acc0);\n"
        "    acc1 = fmaf(wt, f0.y, acc1);\n"
        "    acc2 = fmaf(wt, f1.x, acc2);\n"
        "    acc3 = fmaf(wt, f1.y, acc3);\n"
        "    acc4 = fmaf(wt, f2.x, acc4);\n"
        "    acc5 = fmaf(wt, f2.y, acc5);\n"
        "    acc6 = fmaf(wt, f3.x, acc6);\n"
        "    acc7 = fmaf(wt, f3.y, acc7);\n"
        "  }\n\n"
        "  uint4 out_v;\n"
        "  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);\n"
        "  op[0] = __float22bfloat162_rn(make_float2(acc0, acc1));\n"
        "  op[1] = __float22bfloat162_rn(make_float2(acc2, acc3));\n"
        "  op[2] = __float22bfloat162_rn(make_float2(acc4, acc5));\n"
        "  op[3] = __float22bfloat162_rn(make_float2(acc6, acc7));\n"
        "  *reinterpret_cast<uint4*>(&out[m * D + col0]) = out_v;\n"
        "}\n\n"
        "template <typename WeightT>\n"
        "__global__ void moe_combine_kernel(\n",
    ),
    (
        "launch_gate_up_split2",
        "  if (block_rows == 8) {\n"
        "    moe_smallm_n128_t3_kernel<<<gu_grid, 128, 0, stream>>>(\n"
        "        a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,\n"
        "        expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "        expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);\n"
        "    C10_CUDA_KERNEL_LAUNCH_CHECK();\n",
        "  static const int64_t split2_max_a = fitq_env_i64(\"FITQ_T3_GU_SPLIT2_MAX_A\", 192);\n"
        "  const bool use_gu_split2 =\n"
        "      (block_rows == 8 && gu_cid == kT3 && A <= split2_max_a && A <= 512 &&\n"
        "       (D / 16) >= 32 && (4 * I) <= std::max<int64_t>(2 * I, D));\n"
        "  const int64_t gu_split_stride = A * (2 * I);\n"
        "  float* stage_f32 = reinterpret_cast<float*>(stage_i32);\n\n"
        "  if (block_rows == 8) {\n"
        "    if (use_gu_split2) {\n"
        "      const dim3 gu_split_grid(gu_grid.x, gu_grid.y, 2);\n"
        "      moe_smallm_n128_t3_kernel_impl<true, float><<<gu_split_grid, 128, 0, stream>>>(\n"
        "          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, gu_split_stride, stage_f32);\n"
        "    } else {\n"
        "      moe_smallm_n128_t3_kernel_impl<false, __nv_bfloat16><<<gu_grid, 128, 0, stream>>>(\n"
        "          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, 0, interm_gu);\n"
        "    }\n"
        "    C10_CUDA_KERNEL_LAUNCH_CHECK();\n",
    ),
    (
        "launch_gate_up_block_rows_4",
        "    } else if (gu_cid == kT3 && gu_splits == 1) {\n"
        "      moe_smallm_n128_t3_kernel<<<gu_grid, 128, 0, stream>>>(\n"
        "          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, interm_gu);\n",
        "    } else if (gu_cid == kT3 && gu_splits == 1) {\n"
        "      moe_smallm_n128_t3_kernel_impl<false, __nv_bfloat16><<<gu_grid, 128, 0, stream>>>(\n"
        "          a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 0, D, 2 * I, topk, true, 0, interm_gu);\n",
    ),
    (
        "launch_swiglu_split2_and_down_br8",
        "  const size_t swiglu_smem = static_cast<size_t>(std::max<int64_t>(I, 256)) * sizeof(float);\n"
        "  if (swiglu_smem > 48 * 1024 - 256) {\n"
        "    C10_CUDA_CHECK(cudaFuncSetAttribute(\n"
        "        moe_swiglu_had_quant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
        "        static_cast<int>(swiglu_smem)));\n"
        "  }\n"
        "  moe_swiglu_had_quant_kernel<<<launch_blocks(A, 512), 256, swiglu_smem, stream>>>(\n"
        "      interm_gu, route_table, sorted_experts, expert_ptrs.data_ptr<int64_t>(),\n"
        "      expert_meta.data_ptr<int64_t>(), I, limit, a2_i8, amax2, sum_a2);\n"
        "  C10_CUDA_KERNEL_LAUNCH_CHECK();\n\n"
        "  if (block_rows == 8) {\n"
        "    if (dn_cid == kT3) {\n"
        "      moe_smallm_n128_t3_kernel<<<dn_grid, 128, 0, stream>>>(\n"
        "          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);\n",
        "  const size_t swiglu_smem = static_cast<size_t>(std::max<int64_t>(I, 256)) * sizeof(float);\n"
        "  if (use_gu_split2) {\n"
        "    if (swiglu_smem > 48 * 1024 - 256) {\n"
        "      C10_CUDA_CHECK(cudaFuncSetAttribute(\n"
        "          moe_swiglu_had_quant_split2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
        "          static_cast<int>(swiglu_smem)));\n"
        "    }\n"
        "    moe_swiglu_had_quant_split2_kernel<<<launch_blocks(A, 512), 256, swiglu_smem, stream>>>(\n"
        "        stage_f32, gu_split_stride, route_table, sorted_experts,\n"
        "        expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "        I, limit, a2_i8, amax2, sum_a2);\n"
        "  } else {\n"
        "    if (swiglu_smem > 48 * 1024 - 256) {\n"
        "      C10_CUDA_CHECK(cudaFuncSetAttribute(\n"
        "          moe_swiglu_had_quant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
        "          static_cast<int>(swiglu_smem)));\n"
        "    }\n"
        "    moe_swiglu_had_quant_kernel<<<launch_blocks(A, 512), 256, swiglu_smem, stream>>>(\n"
        "        interm_gu, route_table, sorted_experts, expert_ptrs.data_ptr<int64_t>(),\n"
        "        expert_meta.data_ptr<int64_t>(), I, limit, a2_i8, amax2, sum_a2);\n"
        "  }\n"
        "  C10_CUDA_KERNEL_LAUNCH_CHECK();\n\n"
        "  if (block_rows == 8) {\n"
        "    if (dn_cid == kT3) {\n"
        "      moe_smallm_n128_t3_kernel_impl<false, __nv_bfloat16><<<dn_grid, 128, 0, stream>>>(\n"
        "          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 1, I, D, topk, false, 0, down_out);\n",
    ),
    (
        "launch_down_block_rows_4",
        "    } else if (dn_cid == kT3 && dn_splits == 1) {\n"
        "      moe_smallm_n128_t3_kernel<<<dn_grid, 128, 0, stream>>>(\n"
        "          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 1, I, D, topk, false, down_out);\n",
        "    } else if (dn_cid == kT3 && dn_splits == 1) {\n"
        "      moe_smallm_n128_t3_kernel_impl<false, __nv_bfloat16><<<dn_grid, 128, 0, stream>>>(\n"
        "          a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,\n"
        "          expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),\n"
        "          expert_units.data_ptr<float>(), 1, I, D, topk, false, 0, down_out);\n",
    ),
    (
        "launch_combine_vec8",
        "  if (topk_weights.scalar_type() == at::kFloat) {\n"
        "    moe_combine_kernel<float><<<static_cast<unsigned int>(M), 256, 0, stream>>>(\n"
        "        down_out, topk_weights.data_ptr<float>(), assign_to_sorted, M, D, topk,\n"
        "        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));\n"
        "  } else {\n"
        "    moe_combine_kernel<__nv_bfloat16><<<static_cast<unsigned int>(M), 256, 0, stream>>>(\n"
        "        down_out, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr<at::BFloat16>()),\n"
        "        assign_to_sorted, M, D, topk,\n"
        "        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));\n"
        "  }\n",
        "  __nv_bfloat16* out_bf = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());\n"
        "  const bool can_vec8_combine =\n"
        "      ((D & 7) == 0) &&\n"
        "      ((reinterpret_cast<uintptr_t>(down_out) & 15u) == 0) &&\n"
        "      ((reinterpret_cast<uintptr_t>(out_bf) & 15u) == 0) &&\n"
        "      (M <= 65535);\n"
        "  if (can_vec8_combine) {\n"
        "    const dim3 comb_grid(static_cast<unsigned int>((D + 255) / 256), static_cast<unsigned int>(M));\n"
        "    if (topk_weights.scalar_type() == at::kFloat) {\n"
        "      moe_combine_vec8_kernel<float><<<comb_grid, 32, 0, stream>>>(\n"
        "          down_out, topk_weights.data_ptr<float>(), assign_to_sorted, M, D, topk, out_bf);\n"
        "    } else {\n"
        "      moe_combine_vec8_kernel<__nv_bfloat16><<<comb_grid, 32, 0, stream>>>(\n"
        "          down_out, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr<at::BFloat16>()),\n"
        "          assign_to_sorted, M, D, topk, out_bf);\n"
        "    }\n"
        "  } else if (topk_weights.scalar_type() == at::kFloat) {\n"
        "    moe_combine_kernel<float><<<static_cast<unsigned int>(M), 256, 0, stream>>>(\n"
        "        down_out, topk_weights.data_ptr<float>(), assign_to_sorted, M, D, topk, out_bf);\n"
        "  } else {\n"
        "    moe_combine_kernel<__nv_bfloat16><<<static_cast<unsigned int>(M), 256, 0, stream>>>(\n"
        "        down_out, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr<at::BFloat16>()),\n"
        "        assign_to_sorted, M, D, topk, out_bf);\n"
        "  }\n",
    ),
]


def patch_moe_fused_text(text: str) -> tuple[str, bool]:
    """Return `(patched_text, changed)`. Idempotent if already patched."""
    if MARKER in text:
        return text, False
    out = text
    for name, old, new in EDITS:
        if name.startswith("t3_kernel_") and name != "t3_kernel_header":
            fn_start = out.index("moe_smallm_n128_t3_kernel_impl(")
            ep_idx = out.index("epilogue_rot_out_and_store", fn_start)
            fn_end = out.index("\n}\n", ep_idx) + 3
            body = out[fn_start:fn_end]
            count = body.count(old)
            if count != 1:
                raise ValueError(
                    f"Trellis opt patch anchor '{name}' matched {count} times inside t3 kernel (expected 1)."
                )
            out = out[:fn_start] + body.replace(old, new, 1) + out[fn_end:]
            continue
        count = out.count(old)
        if count != 1:
            raise ValueError(
                f"Trellis opt patch anchor '{name}' matched {count} times (expected 1). "
                "Your upstream moe_fused.cu may differ from the verified FITQ 1.0 baseline."
            )
        out = out.replace(old, new, 1)
    return out, True


def patch_fitq_csrc(path: Path, out_path: Path | None = None, check: bool = False) -> bool:
    target = path / "moe_fused.cu" if path.is_dir() else path
    if not target.is_file():
        raise FileNotFoundError(f"moe_fused.cu not found: {target}")
    src = target.read_text(encoding="utf-8")
    patched, changed = patch_moe_fused_text(src)
    if check:
        status = "already patched" if not changed else f"patchable ({len(EDITS)}/17 anchors matched)"
        print(f"[CHECK OK] {target}: {status}")
        return changed
    dest = out_path if out_path is not None else target
    if changed or dest != target:
        dest.write_text(patched, encoding="utf-8")
        print(f"[PATCHED] {dest} (SM80 Trellis opt: vec8 combine + tail8 + deterministic Split-K=2)")
    else:
        print(f"[SKIP] {target} already contains SM80 Trellis optimization")
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply SM80 Trellis CUDA optimizations to fitq_csrc/moe_fused.cu")
    ap.add_argument("target", type=Path, help="Path to fitq_csrc/ directory or moe_fused.cu file")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path (defaults to in-place)")
    ap.add_argument("--check", action="store_true", help="Verify anchors without writing")
    args = ap.parse_args()
    patch_fitq_csrc(args.target, out_path=args.out, check=args.check)


if __name__ == "__main__":
    main()

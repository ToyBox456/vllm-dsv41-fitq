# SPDX-License-Identifier: Apache-2.0
"""Native FITQ 1.0 (t3) TP-sharded + 2-bucket MXFP4/FITQ hybrid MoE methods
for DeepSeek-V4.1-Flash on vLLM 0.35.0 (SM80 CMP 170HX).

Supports:
  - Pure FITQ t3 layers (H == 0): 1-kernel `_fitq_C.fitq_moe_fused` (A8 INT8 TC).
  - 2-Bucket hybrid layers (H > 0, C > 0):
      * Hot experts [0 .. H-1]  -> stock Marlin MXFP4 (`Mxfp4MoEMethod`, finalized)
      * Cold experts [H .. K-1] -> `_fitq_C.fitq_moe_fused` (`expert_map=[-1]*H + [0..C-1]`)
  - Exact TP=1/2/4 sharding via 16x16 tile slicing (`rot_in=1024/128`, `rot_out=128`).
  - Zero host-sync, CUDA-Graph-safe forward path with one shared GPU workspace
    reused across all FITQ layers on each device.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.quantization.mxfp4 import (
    Mxfp4MoEMethod,
    triton_weight,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger(__name__)

# FITQ 1.0 t3 constants (matches codec.cuh / common.cuh)
_FITQ_CODE_W = {
    "t2": (16, 32347),
    "t2p5": (20, 32347),
    "t3": (24, 32347),
    "t3p5": (28, 5376),
    "t4": (32, 7296),
    "t5": (40, 29312),
    "t6": (48, 28800),
}

_FITQ_OPS = None
_MANIFEST_CACHE: dict[str, dict[str, Any]] = {}
_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}


def _load_fitq_ops():
    global _FITQ_OPS
    if _FITQ_OPS is not None:
        return _FITQ_OPS

    candidates: list[Path] = []
    env_so = os.environ.get("VLLM_DSV41_FITQ_EXT", "").strip()
    if env_so:
        candidates.append(Path(env_so))
    candidates.append(Path(__file__).resolve().with_name("_fitq_C.so"))

    so_path = next((p for p in candidates if p.is_file()), None)
    if so_path is None:
        raise FileNotFoundError(
            "FITQ CUDA extension _fitq_C.so not found; checked: "
            + ", ".join(str(p) for p in candidates)
        )
    spec = importlib.util.spec_from_file_location("_fitq_C", str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _FITQ_OPS = torch.ops._fitq_C
    logger.info_once("Loaded DeepSeek-V4.1 FITQ CUDA extension from %s", so_path)
    return _FITQ_OPS


def _get_manifest(manifest_path: Path) -> dict[str, Any]:
    key = str(manifest_path.resolve())
    m = _MANIFEST_CACHE.get(key)
    if m is None:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        _MANIFEST_CACHE[key] = m
    return m


def _get_shared_workspace(
    device: torch.device,
    max_rows: int,
    hidden_size: int,
    intermediate_size: int,
    topk: int,
    local_experts: int,
) -> tuple[torch.Tensor, int]:
    fitq_ops = _load_fitq_ops()
    req_words = int(
        fitq_ops.fitq_moe_workspace_size(
            max_rows, hidden_size, intermediate_size, topk, local_experts
        )
    )
    key = (device.type, device.index if device.index is not None else 0)
    prev = _SHARED_WS.get(key)
    if prev is not None and prev[0].numel() >= req_words:
        return prev[0], min(prev[1], max_rows) if prev[1] < max_rows else prev[1]
    ws = torch.empty((req_words,), dtype=torch.int32, device=device)
    _SHARED_WS[key] = (ws, max_rows)
    return ws, max_rows


def _read_part(f, rel_off: int, length: int, dtype) -> np.ndarray:
    f.seek(rel_off)
    buf = f.read(length)
    if len(buf) != length:
        raise IOError(f"FITQ short read: got {len(buf)}, expected {length}")
    return np.frombuffer(buf, dtype=dtype).copy()


def _extract_sign_slice(words_u32: np.ndarray, start: int, stop: int) -> np.ndarray:
    assert start % 32 == 0 and stop % 32 == 0
    return np.ascontiguousarray(words_u32[start // 32 : stop // 32].view(np.int32))


def _concat_sign_slices(
    words_u32: np.ndarray, slices: list[tuple[int, int]]
) -> np.ndarray:
    parts = [words_u32[a // 32 : b // 32] for a, b in slices]
    return np.ascontiguousarray(np.concatenate(parts, axis=0).view(np.int32))


def _pack_fitq_layer_for_tp(
    manifest_path: Path,
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    device: torch.device,
    is_dummy: bool = False,
) -> dict[str, Any]:
    fitq_ops = _load_fitq_ops()
    manifest = _get_manifest(manifest_path)
    l_meta = manifest["layers"][str(layer_idx)]
    n_fp4 = int(l_meta["n_fp4"])
    n_fitq = int(l_meta["n_fitq"])
    assert n_fitq > 0

    I_loc = int(intermediate_size_per_partition)
    I_full = I_loc * tp_size
    D = int(hidden_size)
    assert I_loc % 16 == 0 and D % 16 == 0
    i0 = tp_rank * I_loc
    i1 = i0 + I_loc

    fitq_dir = manifest_path.parent
    signs_tensors = manifest["signs_tensors"]
    shared_gu_sign_name = l_meta["shared_gu_sign_in"]
    gu_si_info = signs_tensors[shared_gu_sign_name]
    shared_gu_rot_in = int(gu_si_info["block"])

    def align16(n: int) -> int:
        return (n + 15) // 16 * 16

    raw_chunks: list[bytes] = []
    offsets_list: list[list[list[int]]] = []
    meta_host = np.zeros((n_fitq, 2, 6), dtype=np.int64)
    units_host = np.zeros((n_fitq, 2), dtype=np.float32)
    cur_off = 0

    def push_bytes(b: bytes) -> int:
        nonlocal cur_off
        pad = align16(cur_off) - cur_off
        if pad:
            raw_chunks.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        raw_chunks.append(b)
        cur_off += len(b)
        return off

    cid_set_gu: set[int] = set()
    cid_set_dn: set[int] = set()

    if is_dummy:
        shared_gu_sign = torch.zeros(((D + 31) // 32,), dtype=torch.int32, device=device)
        cid_t3 = int(fitq_ops.fitq_code_id("t3"))
        w_t3, c256_t3 = _FITQ_CODE_W["t3"]
        gu_st_b = bytes((2 * I_loc // 16) * (D // 16) * w_t3 * 4)
        gu_sr_b = bytes(2 * I_loc * 2)
        gu_os_b = bytes(((2 * I_loc + 31) // 32) * 4)
        dn_st_b = bytes((D // 16) * (I_loc // 16) * w_t3 * 4)
        dn_sr_b = bytes(D * 2)
        dn_si_b = bytes(((I_loc + 31) // 32) * 4)
        dn_os_b = bytes(((D + 31) // 32) * 4)
        for e_idx in range(n_fitq):
            offsets_list.append([
                [push_bytes(gu_st_b), push_bytes(gu_sr_b), -2, push_bytes(gu_os_b)],
                [push_bytes(dn_st_b), push_bytes(dn_sr_b), push_bytes(dn_si_b), push_bytes(dn_os_b)],
            ])
            meta_host[e_idx, 0] = [cid_t3, D, 2 * I_loc, shared_gu_rot_in, 128, c256_t3]
            meta_host[e_idx, 1] = [cid_t3, I_loc, D, 128, 128, c256_t3]
            units_host[e_idx, 0] = 0.0209
            units_host[e_idx, 1] = 0.0209
            cid_set_gu.add(cid_t3)
            cid_set_dn.add(cid_t3)
    else:
        with (
            open(fitq_dir / manifest["signs_file"], "rb") as fs,
            open(fitq_dir / l_meta["file"], "rb") as fl,
        ):
            si_off, si_len = gu_si_info["parts"]["bits"]
            shared_gu_sign = torch.from_numpy(
                _read_part(fs, si_off, si_len, np.int32)
            ).to(device)

            for e_idx, exp_rec in enumerate(l_meta["experts"]):
                assert int(exp_rec["local_cold_idx"]) == e_idx
                gu_t = exp_rec["gate_up"]
                dn_t = exp_rec["down"]

                gu_code = str(gu_t["code"])
                dn_code = str(dn_t["code"])
                gu_cid = int(fitq_ops.fitq_code_id(gu_code))
                dn_cid = int(fitq_ops.fitq_code_id(dn_code))
                gu_w, gu_c256 = _FITQ_CODE_W[gu_code]
                dn_w, dn_c256 = _FITQ_CODE_W[dn_code]
                cid_set_gu.add(gu_cid)
                cid_set_dn.add(dn_cid)

                gu_rot_in = int(gu_t["rot_in"])
                gu_rot_out = int(gu_t["rot_out"])
                dn_rot_in = int(dn_t["rot_in"])
                dn_rot_out = int(dn_t["rot_out"])
                assert gu_rot_in == shared_gu_rot_in
                if tp_size > 1:
                    assert I_loc % gu_rot_out == 0 and I_loc % dn_rot_in == 0, (
                        f"TP={tp_size} I_loc={I_loc} incompatible with "
                        f"gu_rot_out={gu_rot_out}, dn_rot_in={dn_rot_in}"
                    )

                # gate_up [2*I_full, D] -> TP slice gate[i0:i1] + up[i0:i1]
                gu_st = _read_part(fl, *gu_t["parts"]["streams"], np.uint32).reshape(
                    (2 * I_full) // 16, D // 16, gu_w
                )
                gu_sr = _read_part(fl, *gu_t["parts"]["s_row"], np.float16).reshape(
                    2 * I_full
                )
                gu_os = _read_part(fl, *gu_t["parts"]["out_signs"], np.uint32)

                if tp_size == 1:
                    gu_st_sl = np.ascontiguousarray(gu_st)
                    gu_sr_sl = np.ascontiguousarray(gu_sr)
                    gu_os_sl = np.ascontiguousarray(gu_os)
                else:
                    g_sl = slice(i0 // 16, i1 // 16)
                    u_sl = slice((I_full + i0) // 16, (I_full + i1) // 16)
                    gu_st_sl = np.ascontiguousarray(
                        np.concatenate([gu_st[g_sl], gu_st[u_sl]], axis=0)
                    )
                    gu_sr_sl = np.ascontiguousarray(
                        np.concatenate(
                            [gu_sr[i0:i1], gu_sr[I_full + i0 : I_full + i1]], axis=0
                        )
                    )
                    gu_os_sl = _concat_sign_slices(
                        gu_os, [(i0, i1), (I_full + i0, I_full + i1)]
                    )

                gu_w_off = push_bytes(gu_st_sl.tobytes())
                gu_sr_off = push_bytes(gu_sr_sl.tobytes())
                gu_os_off = push_bytes(gu_os_sl.tobytes())

                # down [D, I_full] -> TP slice [:, i0:i1]
                dn_st = _read_part(fl, *dn_t["parts"]["streams"], np.uint32).reshape(
                    D // 16, I_full // 16, dn_w
                )
                dn_sr = _read_part(fl, *dn_t["parts"]["s_row"], np.float16).reshape(D)
                dn_os = _read_part(fl, *dn_t["parts"]["out_signs"], np.uint32)
                dn_si_info = signs_tensors[dn_t["sign_in"]]
                dn_si_full = _read_part(fs, *dn_si_info["parts"]["bits"], np.uint32)

                if tp_size == 1:
                    dn_st_sl = np.ascontiguousarray(dn_st)
                    dn_si_sl = np.ascontiguousarray(dn_si_full)
                else:
                    dn_st_sl = np.ascontiguousarray(dn_st[:, i0 // 16 : i1 // 16, :])
                    dn_si_sl = _extract_sign_slice(dn_si_full, i0, i1)
                dn_sr_sl = np.ascontiguousarray(dn_sr)
                dn_os_sl = np.ascontiguousarray(dn_os)

                dn_w_off = push_bytes(dn_st_sl.tobytes())
                dn_sr_off = push_bytes(dn_sr_sl.tobytes())
                dn_si_off = push_bytes(dn_si_sl.tobytes())
                dn_os_off = push_bytes(dn_os_sl.tobytes())

                offsets_list.append([
                    [gu_w_off, gu_sr_off, -2, gu_os_off],
                    [dn_w_off, dn_sr_off, dn_si_off, dn_os_off],
                ])
                meta_host[e_idx, 0] = [gu_cid, D, 2 * I_loc, gu_rot_in, gu_rot_out, gu_c256]
                meta_host[e_idx, 1] = [dn_cid, I_loc, D, dn_rot_in, dn_rot_out, dn_c256]
                units_host[e_idx, 0] = float(gu_t["unit"])
                units_host[e_idx, 1] = float(dn_t["unit"])

    pool_bytes = b"".join(raw_chunks)
    pool_gpu = torch.from_numpy(np.frombuffer(pool_bytes, dtype=np.uint8).copy()).to(
        device
    )
    base_ptr = int(pool_gpu.data_ptr())
    shared_si_ptr = int(shared_gu_sign.data_ptr())

    ptrs_host = np.zeros((n_fitq, 2, 4), dtype=np.int64)
    for e_idx in range(n_fitq):
        for st in range(2):
            for k in range(4):
                o = offsets_list[e_idx][st][k]
                if o == -2:
                    ptrs_host[e_idx, st, k] = shared_si_ptr
                elif o >= 0:
                    ptrs_host[e_idx, st, k] = base_ptr + o
                else:
                    ptrs_host[e_idx, st, k] = 0

    emap = torch.cat(
        [
            torch.full((n_fp4,), -1, dtype=torch.int32, device=device),
            torch.arange(n_fitq, dtype=torch.int32, device=device),
        ],
        dim=0,
    )
    return {
        "pool": pool_gpu,
        "shared_gu_sign": shared_gu_sign,
        "shared_gu_rot_in": shared_gu_rot_in,
        "ptrs": torch.from_numpy(ptrs_host).to(device),
        "meta": torch.from_numpy(meta_host).to(device),
        "units": torch.from_numpy(units_host).to(device),
        "expert_map": emap,
        "gu_code_id": next(iter(cid_set_gu)) if len(cid_set_gu) == 1 else -1,
        "dn_code_id": next(iter(cid_set_dn)) if len(cid_set_dn) == 1 else -1,
        "n_fitq": n_fitq,
    }


class FitqTP2MoEMethod(FusedMoEMethodBase):
    """Single-kernel FITQ 1.0 (t3) TP-sharded FusedMoE method for vLLM 0.35.0."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        layer_idx: int,
        n_fp4: int,
        n_fitq: int,
        manifest_path: Path,
    ):
        super().__init__(moe)
        self.layer_idx = int(layer_idx)
        self.n_fp4 = int(n_fp4)
        self.n_fitq = int(n_fitq)
        self.manifest_path = Path(manifest_path)

        vllm_cfg = get_current_vllm_config()
        self._max_num_batched_tokens = max(
            int(vllm_cfg.scheduler_config.max_num_batched_tokens), 512
        )
        self._is_dummy = vllm_cfg.load_config.load_format == "dummy"
        self.hidden_size = 0
        self.intermediate_size = 0
        self.swiglu_limit = 0.0
        self.shared_gu_rot_in = 1024
        self.gu_code_id = -1
        self.dn_code_id = -1
        self._ws_max_rows = 0
        self._ws: torch.Tensor | None = None

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ MoE requires bfloat16, got {params_dtype}")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size_per_partition)
        self.swiglu_limit = float(getattr(layer, "swiglu_limit", 10.0) or 0.0)
        layer.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        device = (
            layer.w13_weight.device
            if hasattr(layer, "w13_weight") and layer.w13_weight is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        packed = _pack_fitq_layer_for_tp(
            manifest_path=self.manifest_path,
            layer_idx=self.layer_idx,
            tp_rank=tp_rank,
            tp_size=tp_size,
            hidden_size=self.hidden_size,
            intermediate_size_per_partition=self.intermediate_size,
            device=device,
            is_dummy=self._is_dummy,
        )
        layer.register_buffer("fitq_expert_pool", packed["pool"], persistent=False)
        layer.register_buffer("fitq_shared_gu_sign", packed["shared_gu_sign"], persistent=False)
        layer.register_buffer("fitq_expert_ptrs", packed["ptrs"], persistent=False)
        layer.register_buffer("fitq_expert_meta", packed["meta"], persistent=False)
        layer.register_buffer("fitq_expert_units", packed["units"], persistent=False)
        layer.register_buffer("fitq_expert_map", packed["expert_map"], persistent=False)

        self.shared_gu_rot_in = int(packed["shared_gu_rot_in"])
        self.gu_code_id = int(packed["gu_code_id"])
        self.dn_code_id = int(packed["dn_code_id"])

        ws, ws_rows = _get_shared_workspace(
            device=device,
            max_rows=self._max_num_batched_tokens,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            topk=int(layer.top_k),
            local_experts=int(packed["n_fitq"]),
        )
        self._ws = ws
        self._ws_max_rows = ws_rows

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        M = x.shape[0]
        if M == 0:
            return torch.empty_like(x)
        fitq_ops = _load_fitq_ops()
        x_bf = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        w_f = topk_weights if (topk_weights.dtype in (torch.float32, torch.bfloat16) and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()

        out = torch.empty_like(x_bf)
        assert self._ws is not None
        if M <= self._ws_max_rows:
            fitq_ops.fitq_moe_fused(
                x_bf,
                ids_i32,
                w_f,
                layer.fitq_expert_ptrs,
                layer.fitq_expert_meta,
                layer.fitq_expert_units,
                layer.fitq_expert_map,
                layer.fitq_shared_gu_sign,
                self.shared_gu_rot_in,
                self.intermediate_size,
                self.swiglu_limit,
                out,
                self._ws,
                self.gu_code_id,
                self.dn_code_id,
            )
            return out

        step = self._ws_max_rows
        for s0 in range(0, M, step):
            s1 = min(M, s0 + step)
            fitq_ops.fitq_moe_fused(
                x_bf[s0:s1],
                ids_i32[s0:s1],
                w_f[s0:s1],
                layer.fitq_expert_ptrs,
                layer.fitq_expert_meta,
                layer.fitq_expert_units,
                layer.fitq_expert_map,
                layer.fitq_shared_gu_sign,
                self.shared_gu_rot_in,
                self.intermediate_size,
                self.swiglu_limit,
                out[s0:s1],
                self._ws,
                self.gu_code_id,
                self.dn_code_id,
            )
        return out


class FitqHybrid2BucketMoEMethod(Mxfp4MoEMethod):
    """2-Bucket Hot MXFP4 [0..H-1] + Cold FITQ t3 [H..K-1] MoE method.

    Uses finalized `MarlinExperts` (non-deferring) for the H hot MXFP4 experts
    and `_fitq_C.fitq_moe_fused` for the C cold FITQ experts, summing both
    partial TP outputs in-place before FusedMoE's TP all-reduce.
    """

    def __init__(
        self,
        moe: FusedMoEConfig,
        layer_idx: int,
        n_fp4: int,
        n_fitq: int,
        manifest_path: Path,
    ):
        hot_moe = dataclasses.replace(moe, num_local_experts=int(n_fp4))
        super().__init__(hot_moe, activation_key=kMxfp8Dynamic)
        self.layer_idx = int(layer_idx)
        self.n_fp4 = int(n_fp4)
        self.n_fitq = int(n_fitq)
        self.fitq_cold = FitqTP2MoEMethod(
            moe=moe,
            layer_idx=layer_idx,
            n_fp4=n_fp4,
            n_fitq=n_fitq,
            manifest_path=manifest_path,
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        super().create_weights(
            layer=layer,
            num_experts=self.n_fp4,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        self.fitq_cold.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        super().process_weights_after_loading(layer)
        self.fitq_cold.process_weights_after_loading(layer)
        dev = layer.fitq_expert_map.device
        hot_emap = torch.cat(
            [
                torch.arange(self.n_fp4, dtype=torch.int32, device=dev),
                torch.full((self.n_fitq,), -1, dtype=torch.int32, device=dev),
            ],
            dim=0,
        )
        layer.register_buffer("fitq_hot_expert_map", hot_emap, persistent=False)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert not self.is_monolithic
        assert self.moe_kernel is not None

        out_hot = self.moe_kernel.apply(
            hidden_states=x,
            w1=triton_weight(layer, "w13_weight"),
            w2=triton_weight(layer, "w2_weight"),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            expert_map=layer.fitq_hot_expert_map,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
        out_cold = self.fitq_cold.apply(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        out_cold.add_(out_hot)
        return out_cold


def maybe_fitq_hybrid_moe_method(
    moe: FusedMoEConfig, prefix: str
) -> FusedMoEMethodBase | None:
    """Return FitqTP2MoEMethod or FitqHybrid2BucketMoEMethod if this backbone
    MoE layer is configured in `hf_config.fitq_hybrid_experts`."""
    import re

    m = re.search(r"(?:^|\.)layers\.(\d+)\.ffn\.experts$", prefix)
    if m is None:
        return None
    vllm_cfg = get_current_vllm_config()
    hf_cfg = vllm_cfg.model_config.hf_config
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    fitq_cfg = getattr(tc, "fitq_hybrid_experts", None) or getattr(
        hf_cfg, "fitq_hybrid_experts", None
    )
    if not isinstance(fitq_cfg, dict):
        return None
    layer_idx = int(m.group(1))
    num_layers = int(getattr(tc, "num_hidden_layers", 40))
    if layer_idx < 0 or layer_idx >= num_layers:
        # MTP / DSpark layers (40..42) always stay native MXFP4
        return None

    n_fp4 = int(fitq_cfg["n_fp4_per_layer"][layer_idx])
    n_fitq = int(fitq_cfg["n_fitq_per_layer"][layer_idx])
    if n_fitq <= 0:
        return None

    model_dir = Path(vllm_cfg.model_config.model)
    manifest_path = model_dir / str(fitq_cfg["manifest"])
    if n_fp4 <= 0:
        return FitqTP2MoEMethod(
            moe=moe,
            layer_idx=layer_idx,
            n_fp4=0,
            n_fitq=n_fitq,
            manifest_path=manifest_path,
        )
    return FitqHybrid2BucketMoEMethod(
        moe=moe,
        layer_idx=layer_idx,
        n_fp4=n_fp4,
        n_fitq=n_fitq,
        manifest_path=manifest_path,
    )

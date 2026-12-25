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
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
_PREPACK_INDEX_CACHE: dict[str, dict[str, Any] | None] = {}
_PREPACK_READERS: dict[tuple[str, int, str, int], "_PrepackedRankReader"] = {}
_LEGACY_LOAD_STATS: dict[tuple[str, int], list[float]] = {}
_DEFER_FITQ_LOAD: bool = False


@contextmanager
def defer_fitq_pool_load():
    """Defer FITQ pool materialization during target `load_model()` so
    `model_runner` can close & trim the target `weights` CuMemAllocator pool
    (reclaiming ~7 GiB of freed PWAL segments, PyTorch #145168) before
    allocating the 54.61 GiB/rank FITQ pools."""
    global _DEFER_FITQ_LOAD
    prev = _DEFER_FITQ_LOAD
    _DEFER_FITQ_LOAD = True
    try:
        yield
    finally:
        _DEFER_FITQ_LOAD = prev


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _pread_exact(fd: int, mv: memoryview, file_off: int, nbytes: int) -> None:
    done = 0
    while done < nbytes:
        got = os.preadv(fd, [mv[done:nbytes]], file_off + done)
        if got <= 0:
            raise IOError(
                f"FITQ prepack short read at offset {file_off + done}: "
                f"got {got}, expected {nbytes - done}"
            )
        done += got


class _PrepackedRankReader:
    """Streams pre-sharded, 4096-aligned FITQ pools straight into VRAM via
    O_DIRECT + pinned double-buffered async H2D transfers."""

    _CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB (multiple of 4096)

    def __init__(
        self,
        prepack_dir: Path,
        tp_rank: int,
        device: torch.device,
        index_data: dict[str, Any],
    ) -> None:
        self.prepack_dir = prepack_dir
        self.tp_rank = tp_rank
        self.device = device
        self.index_data = index_data
        self.rank_info = index_data["ranks"][str(tp_rank)]
        self.layers_info: dict[str, dict[str, Any]] = self.rank_info["layers"]
        self.code_names: list[str] = list(index_data["code_names"])
        self.remaining_layers: set[int] = {int(k) for k in self.layers_info.keys()}
        self._loaded_layers = 0
        self._loaded_bytes = 0
        self._load_elapsed = 0.0

        self._bin_path = prepack_dir / self.rank_info["bin"]
        self._meta_npz = np.load(prepack_dir / self.rank_info["meta"])

        self._io_threads = max(
            1, int(os.environ.get("VLLM_DSV41_FITQ_IO_THREADS", "2") or "2")
        )
        want_direct = _env_flag("VLLM_DSV41_FITQ_DIRECT", True) and hasattr(
            os, "O_DIRECT"
        )
        self._use_direct = False
        self._direct_via_mmap = False
        self._fd = -1
        if want_direct:
            try:
                self._fd = os.open(str(self._bin_path), os.O_RDONLY | os.O_DIRECT)
                self._use_direct = True
            except OSError:
                self._fd = -1
        if self._fd < 0:
            self._fd = os.open(str(self._bin_path), os.O_RDONLY)

        self._is_cuda = device.type == "cuda"
        self._raw_bufs: list[torch.Tensor] = []
        self._bufs: list[torch.Tensor] = []
        self._mvs: list[memoryview] = []
        self._mmap_staging: list[mmap.mmap] = []
        self._mmap_mvs: list[memoryview] = []
        for _ in range(2):
            raw = torch.empty(
                (self._CHUNK_BYTES + 4096,),
                dtype=torch.uint8,
                pin_memory=self._is_cuda,
            )
            pad = (-raw.data_ptr()) & 4095
            buf = raw[pad : pad + self._CHUNK_BYTES]
            assert buf.data_ptr() % 4096 == 0
            self._raw_bufs.append(raw)
            self._bufs.append(buf)
            self._mvs.append(memoryview(buf.numpy()))

        if self._is_cuda:
            with torch.cuda.device(device):
                self._copy_stream = torch.cuda.Stream(device=device)
                self._slot_events = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self._copy_stream = None
            self._slot_events = []
        self._executor = (
            ThreadPoolExecutor(max_workers=self._io_threads)
            if self._io_threads > 1
            else None
        )
        self._closed = False

    def _enable_mmap_direct_staging(self) -> None:
        if not self._mmap_staging:
            for _ in range(2):
                mm = mmap.mmap(-1, self._CHUNK_BYTES)
                self._mmap_staging.append(mm)
                self._mmap_mvs.append(memoryview(mm))
        self._direct_via_mmap = True

    def _switch_to_buffered(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
        self._fd = os.open(str(self._bin_path), os.O_RDONLY)
        self._use_direct = False
        self._direct_via_mmap = False

    def _parallel_pread(
        self, mv: memoryview, file_off: int, nbytes: int
    ) -> None:
        if self._executor is None or nbytes < 8 * 1024 * 1024:
            _pread_exact(self._fd, mv, file_off, nbytes)
            return
        n_thr = min(self._io_threads, max(1, nbytes // (4 * 1024 * 1024)))
        step = ((nbytes + n_thr - 1) // n_thr + 4095) // 4096 * 4096
        futs = []
        rel = 0
        while rel < nbytes:
            sub = min(step, nbytes - rel)
            futs.append(
                self._executor.submit(
                    _pread_exact, self._fd, mv[rel : rel + sub], file_off + rel, sub
                )
            )
            rel += sub
        for fut in futs:
            fut.result()

    def _read_chunk_into_slot(
        self, slot: int, file_off: int, disk_len: int
    ) -> None:
        if self._use_direct and not self._direct_via_mmap:
            try:
                self._parallel_pread(self._mvs[slot], file_off, disk_len)
                return
            except OSError as exc:
                # Some NVIDIA drivers reject O_DIRECT directly into cudaHostAlloc
                # pages (EFAULT/EINVAL). Keep O_DIRECT at full NVMe bandwidth by
                # landing into page-aligned anonymous mmap and memcpying to pinned.
                try:
                    self._enable_mmap_direct_staging()
                    self._parallel_pread(self._mmap_mvs[slot], file_off, disk_len)
                    self._mvs[slot][:disk_len] = self._mmap_mvs[slot][:disk_len]
                    logger.info_once(
                        "FITQ prepack O_DIRECT via mmap staging enabled (%s)", exc
                    )
                    return
                except OSError as exc2:
                    logger.info_once(
                        "FITQ prepack O_DIRECT unavailable (%s); falling back to buffered preadv",
                        exc2,
                    )
                    self._switch_to_buffered()

        if self._use_direct and self._direct_via_mmap:
            self._parallel_pread(self._mmap_mvs[slot], file_off, disk_len)
            self._mvs[slot][:disk_len] = self._mmap_mvs[slot][:disk_len]
            return

        self._parallel_pread(self._mvs[slot], file_off, disk_len)
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(
                    self._fd, file_off, disk_len, os.POSIX_FADV_DONTNEED
                )
            except OSError:
                pass

    def load_layer(self, layer_idx: int, fitq_ops) -> dict[str, Any]:
        t0 = time.perf_counter()
        l_info = self.layers_info[str(layer_idx)]
        file_offset = int(l_info["offset"])
        pool_nbytes = int(l_info["pool_nbytes"])
        disk_nbytes = int(l_info["disk_nbytes"])
        n_fp4 = int(l_info["n_fp4"])
        n_fitq = int(l_info["n_fitq"])
        shared_gu_rot_in = int(l_info["shared_gu_rot_in"])

        pool_ctx = None
        if self._is_cuda:
            try:
                vllm_cfg = get_current_vllm_config()
                if vllm_cfg.model_config.enable_cumem_allocator:
                    from vllm.device_allocator import get_mem_allocator_instance

                    pool_ctx = get_mem_allocator_instance().use_memory_pool(tag="fitq")
            except Exception:
                pool_ctx = None

        if pool_ctx is not None:
            with pool_ctx:
                pool_gpu = torch.empty(
                    (pool_nbytes,), dtype=torch.uint8, device=self.device
                )
        else:
            pool_gpu = torch.empty(
                (pool_nbytes,), dtype=torch.uint8, device=self.device
            )

        if self._is_cuda and self._copy_stream is not None:
            self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))

        slot = 0
        try:
            for chunk_off in range(0, disk_nbytes, self._CHUNK_BYTES):
                chunk_disk_len = min(self._CHUNK_BYTES, disk_nbytes - chunk_off)
                copy_len = min(chunk_disk_len, pool_nbytes - chunk_off)
                if self._is_cuda:
                    self._slot_events[slot].synchronize()
                self._read_chunk_into_slot(slot, file_offset + chunk_off, chunk_disk_len)
                if copy_len > 0:
                    if self._is_cuda:
                        assert self._copy_stream is not None
                        with torch.cuda.stream(self._copy_stream):
                            pool_gpu[chunk_off : chunk_off + copy_len].copy_(
                                self._bufs[slot][:copy_len], non_blocking=True
                            )
                            self._slot_events[slot].record(self._copy_stream)
                    else:
                        pool_gpu[chunk_off : chunk_off + copy_len].copy_(
                            self._bufs[slot][:copy_len]
                        )
                slot ^= 1
        except Exception:
            self.close()
            raise

        pfx = f"L{layer_idx}_"
        shared_gu_sign_np = np.ascontiguousarray(
            self._meta_npz[f"{pfx}shared_gu_sign"], dtype=np.int32
        )
        shared_gu_sign = torch.from_numpy(shared_gu_sign_np).to(self.device)

        offsets = np.asarray(self._meta_npz[f"{pfx}offsets"], dtype=np.int64)
        base_ptr = int(pool_gpu.data_ptr())
        shared_si_ptr = int(shared_gu_sign.data_ptr())
        ptrs_host = np.where(
            offsets == -2,
            shared_si_ptr,
            np.where(offsets >= 0, base_ptr + offsets, 0),
        ).astype(np.int64, copy=False)

        code_id_lut = np.array(
            [int(fitq_ops.fitq_code_id(c)) for c in self.code_names], dtype=np.int64
        )
        meta_host = np.array(
            self._meta_npz[f"{pfx}meta"], dtype=np.int64, copy=True
        )
        meta_host[:, :, 0] = code_id_lut[meta_host[:, :, 0]]
        units_host = np.ascontiguousarray(
            self._meta_npz[f"{pfx}units"], dtype=np.float32
        )

        gu_cids = {int(fitq_ops.fitq_code_id(c)) for c in l_info["gu_codes"]}
        dn_cids = {int(fitq_ops.fitq_code_id(c)) for c in l_info["dn_codes"]}
        gu_code_id = next(iter(gu_cids)) if len(gu_cids) == 1 else -1
        dn_code_id = next(iter(dn_cids)) if len(dn_cids) == 1 else -1

        emap = torch.cat(
            [
                torch.full((n_fp4,), -1, dtype=torch.int32, device=self.device),
                torch.arange(n_fitq, dtype=torch.int32, device=self.device),
            ],
            dim=0,
        )

        if self._is_cuda and self._copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)

        dt = time.perf_counter() - t0
        self._loaded_layers += 1
        self._loaded_bytes += pool_nbytes
        self._load_elapsed += dt
        self.remaining_layers.discard(layer_idx)

        result = {
            "pool": pool_gpu,
            "shared_gu_sign": shared_gu_sign,
            "shared_gu_rot_in": shared_gu_rot_in,
            "ptrs": torch.from_numpy(ptrs_host).to(self.device),
            "meta": torch.from_numpy(meta_host).to(self.device),
            "units": torch.from_numpy(units_host).to(self.device),
            "expert_map": emap,
            "gu_code_id": gu_code_id,
            "dn_code_id": dn_code_id,
            "n_fitq": n_fitq,
        }

        if not self.remaining_layers:
            if self._is_cuda and self._copy_stream is not None:
                self._copy_stream.synchronize()
            gib = self._loaded_bytes / (1024**3)
            gbps = (self._loaded_bytes / 1e9) / max(self._load_elapsed, 1e-6)
            mode_str = (
                "O_DIRECT+mmap"
                if (self._use_direct and self._direct_via_mmap)
                else ("O_DIRECT" if self._use_direct else "buffered")
            )
            logger.info(
                "FITQ prepacked TP rank=%d loaded %d layers (%.2f GiB) in %.2fs "
                "(%.2f GB/s/rank, mode=%s, threads=%d)",
                self.tp_rank,
                self._loaded_layers,
                gib,
                self._load_elapsed,
                gbps,
                mode_str,
                self._io_threads,
            )
            self.close()
        return result

    def reload_layer_into(self, layer_idx: int, pool_gpu: torch.Tensor) -> None:
        """Stream one layer's prepacked FITQ bytes directly into an existing
        GPU pool tensor in place (preserving data_ptr for Sleep Mode level 2)."""
        t0 = time.perf_counter()
        l_info = self.layers_info[str(layer_idx)]
        file_offset = int(l_info["offset"])
        pool_nbytes = int(l_info["pool_nbytes"])
        disk_nbytes = int(l_info["disk_nbytes"])
        if (
            pool_gpu.dtype != torch.uint8
            or not pool_gpu.is_contiguous()
            or pool_gpu.numel() != pool_nbytes
        ):
            raise ValueError(
                f"FITQ in-place reload buffer mismatch on layer {layer_idx}: "
                f"got shape={tuple(pool_gpu.shape)} dtype={pool_gpu.dtype}, "
                f"expected ({pool_nbytes},) uint8 contiguous"
            )

        if self._is_cuda and self._copy_stream is not None:
            self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))

        slot = 0
        try:
            for chunk_off in range(0, disk_nbytes, self._CHUNK_BYTES):
                chunk_disk_len = min(self._CHUNK_BYTES, disk_nbytes - chunk_off)
                copy_len = min(chunk_disk_len, pool_nbytes - chunk_off)
                if self._is_cuda:
                    self._slot_events[slot].synchronize()
                self._read_chunk_into_slot(slot, file_offset + chunk_off, chunk_disk_len)
                if copy_len > 0:
                    if self._is_cuda:
                        assert self._copy_stream is not None
                        with torch.cuda.stream(self._copy_stream):
                            pool_gpu[chunk_off : chunk_off + copy_len].copy_(
                                self._bufs[slot][:copy_len], non_blocking=True
                            )
                            self._slot_events[slot].record(self._copy_stream)
                    else:
                        pool_gpu[chunk_off : chunk_off + copy_len].copy_(
                            self._bufs[slot][:copy_len]
                        )
                slot ^= 1
        except Exception:
            self.close()
            raise

        if self._is_cuda and self._copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)

        dt = time.perf_counter() - t0
        self._loaded_layers += 1
        self._loaded_bytes += pool_nbytes
        self._load_elapsed += dt
        self.remaining_layers.discard(layer_idx)

        if not self.remaining_layers:
            if self._is_cuda and self._copy_stream is not None:
                self._copy_stream.synchronize()
            gib = self._loaded_bytes / (1024**3)
            gbps = (self._loaded_bytes / 1e9) / max(self._load_elapsed, 1e-6)
            mode_str = (
                "O_DIRECT+mmap"
                if (self._use_direct and self._direct_via_mmap)
                else ("O_DIRECT" if self._use_direct else "buffered")
            )
            logger.info(
                "FITQ prepacked TP rank=%d reloaded %d layers (%.2f GiB) in %.2fs "
                "(%.2f GB/s/rank, mode=%s, threads=%d)",
                self.tp_rank,
                self._loaded_layers,
                gib,
                self._load_elapsed,
                gbps,
                mode_str,
                self._io_threads,
            )
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._is_cuda and self._copy_stream is not None:
            self._copy_stream.synchronize()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for mv in self._mvs:
            mv.release()
        self._mvs.clear()
        self._bufs.clear()
        self._raw_bufs.clear()
        for mv in self._mmap_mvs:
            mv.release()
        self._mmap_mvs.clear()
        for mm in self._mmap_staging:
            mm.close()
        self._mmap_staging.clear()
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if self._meta_npz is not None:
            self._meta_npz.close()
            self._meta_npz = None
        for k, v in list(_PREPACK_READERS.items()):
            if v is self:
                _PREPACK_READERS.pop(k, None)


def _try_get_prepack_reader(
    manifest_path: Path,
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    device: torch.device,
) -> _PrepackedRankReader | None:
    if not _env_flag("VLLM_DSV41_FITQ_PREPACK", True):
        return None
    prepack_dir = manifest_path.resolve().parent / f"prepacked_tp{tp_size}"
    idx_key = str(prepack_dir)
    if idx_key not in _PREPACK_INDEX_CACHE:
        idx_path = prepack_dir / "index.json"
        if idx_path.is_file():
            try:
                _PREPACK_INDEX_CACHE[idx_key] = json.loads(
                    idx_path.read_text(encoding="utf-8")
                )
            except Exception as exc:
                logger.warning("Failed to read FITQ prepack index %s: %s", idx_path, exc)
                _PREPACK_INDEX_CACHE[idx_key] = None
        else:
            _PREPACK_INDEX_CACHE[idx_key] = None

    idx_data = _PREPACK_INDEX_CACHE[idx_key]
    if idx_data is None:
        return None
    if (
        idx_data.get("format") != "fitq_prepacked_v1"
        or int(idx_data.get("tp_size", -1)) != tp_size
        or int(idx_data.get("hidden_size", -1)) != hidden_size
        or int(idx_data.get("intermediate_size_per_partition", -1))
        != intermediate_size_per_partition
    ):
        return None
    rank_info = idx_data.get("ranks", {}).get(str(tp_rank))
    if not rank_info or str(layer_idx) not in rank_info.get("layers", {}):
        return None
    if not (prepack_dir / rank_info["bin"]).is_file() or not (
        prepack_dir / rank_info["meta"]
    ).is_file():
        return None

    dev_idx = device.index if device.index is not None else 0
    rkey = (idx_key, tp_rank, device.type, dev_idx)
    reader = _PREPACK_READERS.get(rkey)
    if reader is None or reader._closed:
        reader = _PrepackedRankReader(
            prepack_dir=prepack_dir,
            tp_rank=tp_rank,
            device=device,
            index_data=idx_data,
        )
        _PREPACK_READERS[rkey] = reader
    return reader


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

    if not is_dummy:
        reader = _try_get_prepack_reader(
            manifest_path=manifest_path,
            layer_idx=layer_idx,
            tp_rank=tp_rank,
            tp_size=tp_size,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            device=device,
        )
        if reader is not None:
            return reader.load_layer(layer_idx, fitq_ops)

    t_leg0 = time.perf_counter()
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
    pool_ctx = None
    if device.type == "cuda":
        try:
            vllm_cfg = get_current_vllm_config()
            if vllm_cfg.model_config.enable_cumem_allocator:
                from vllm.device_allocator import get_mem_allocator_instance

                pool_ctx = get_mem_allocator_instance().use_memory_pool(tag="fitq")
        except Exception:
            pool_ctx = None
    pool_host = torch.from_numpy(np.frombuffer(pool_bytes, dtype=np.uint8).copy())
    if pool_ctx is not None:
        with pool_ctx:
            pool_gpu = pool_host.to(device)
    else:
        pool_gpu = pool_host.to(device)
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
    if not is_dummy:
        dt_leg = time.perf_counter() - t_leg0
        skey = (str(manifest_path.resolve()), tp_rank)
        st = _LEGACY_LOAD_STATS.setdefault(skey, [0.0, 0.0, 0.0])
        st[0] += 1.0
        st[1] += len(pool_bytes)
        st[2] += dt_leg
        total_fitq_layers = sum(
            1 for lm in manifest["layers"].values() if int(lm["n_fitq"]) > 0
        )
        if int(st[0]) >= total_fitq_layers:
            logger.info(
                "FITQ legacy unpack TP rank=%d loaded %d layers (%.2f GiB) in %.2fs (%.2f GB/s/rank)",
                tp_rank,
                int(st[0]),
                st[1] / (1024**3),
                st[2],
                (st[1] / 1e9) / max(st[2], 1e-6),
            )
            _LEGACY_LOAD_STATS.pop(skey, None)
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


def _reload_fitq_layer_inplace(
    manifest_path: Path,
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    pool_gpu: torch.Tensor,
) -> None:
    """Refill `pool_gpu` in place after Sleep Mode level 2."""
    reader = _try_get_prepack_reader(
        manifest_path=manifest_path,
        layer_idx=layer_idx,
        tp_rank=tp_rank,
        tp_size=tp_size,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        device=pool_gpu.device,
    )
    if reader is not None:
        reader.reload_layer_into(layer_idx, pool_gpu)
        return
    packed = _pack_fitq_layer_for_tp(
        manifest_path=manifest_path,
        layer_idx=layer_idx,
        tp_rank=tp_rank,
        tp_size=tp_size,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size_per_partition,
        device=torch.device("cpu"),
        is_dummy=False,
    )
    pool_gpu.copy_(packed["pool"])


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
        self._initialized = False
        self._deferred_load: tuple[RoutedExperts, torch.device] | None = None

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
        if self._initialized:
            # During vLLM reload_weights (layerwise or direct), layerwise detaches
            # non-persistent buffers into kernel_tensors and restores them via
            # _place_kernel_tensors. Never reallocate here; `reload_all_fitq_pools_inplace`
            # refills `layer.fitq_expert_pool` in place once kernel tensors are back.
            return

        device = (
            layer.w13_weight.device
            if hasattr(layer, "w13_weight") and layer.w13_weight is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if _DEFER_FITQ_LOAD:
            self._deferred_load = (layer, device)
            return
        self._materialize_weights(layer, device)

    def _materialize_weights(
        self, layer: RoutedExperts, device: torch.device
    ) -> None:
        if self._initialized:
            self._deferred_load = None
            return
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
        self._initialized = True
        self._deferred_load = None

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
        self._hot_emap_initialized = False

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
        if self.fitq_cold._initialized and not self._hot_emap_initialized:
            self._init_hot_emap(layer)

    def _init_hot_emap(self, layer: RoutedExperts) -> None:
        dev = layer.fitq_expert_map.device
        hot_emap = torch.cat(
            [
                torch.arange(self.n_fp4, dtype=torch.int32, device=dev),
                torch.full((self.n_fitq,), -1, dtype=torch.int32, device=dev),
            ],
            dim=0,
        )
        layer.register_buffer("fitq_hot_expert_map", hot_emap, persistent=False)
        self._hot_emap_initialized = True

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


def finalize_deferred_fitq_loads(model: torch.nn.Module) -> int:
    """Materialize FITQ layers deferred during target `load_model()` in
    ascending `layer_idx` order (sequential O_DIRECT offset order)."""
    pending: list[
        tuple[int, FitqTP2MoEMethod, FitqHybrid2BucketMoEMethod | None]
    ] = []
    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        if isinstance(qm, FitqTP2MoEMethod) and qm._deferred_load is not None:
            pending.append((qm.layer_idx, qm, None))
        elif (
            isinstance(qm, FitqHybrid2BucketMoEMethod)
            and qm.fitq_cold._deferred_load is not None
        ):
            pending.append((qm.fitq_cold.layer_idx, qm.fitq_cold, qm))

    if not pending:
        return 0

    pending.sort(key=lambda x: x[0])
    tp_rank = get_tensor_model_parallel_rank()
    try:
        for _, fitq_m, hybrid_m in pending:
            assert fitq_m._deferred_load is not None
            layer, device = fitq_m._deferred_load
            fitq_m._materialize_weights(layer, device)
            if hybrid_m is not None and not hybrid_m._hot_emap_initialized:
                hybrid_m._init_hot_emap(layer)
    except Exception:
        for k, reader in list(_PREPACK_READERS.items()):
            if k[1] == tp_rank:
                reader.close()
        raise
    return len(pending)


def reload_all_fitq_pools_inplace(model: torch.nn.Module) -> int:
    """Refill every FITQ layer's `fitq_expert_pool` buffer in place (sequential
    O_DIRECT order, preserving GPU virtual addresses for Sleep Mode level 2)."""
    targets: list[tuple[int, FitqTP2MoEMethod, torch.nn.Module]] = []
    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        fitq_m: FitqTP2MoEMethod | None = None
        if isinstance(qm, FitqTP2MoEMethod):
            fitq_m = qm
        elif isinstance(qm, FitqHybrid2BucketMoEMethod):
            fitq_m = qm.fitq_cold
        if fitq_m is not None and fitq_m._initialized and not fitq_m._is_dummy:
            targets.append((fitq_m.layer_idx, fitq_m, mod))

    if not targets:
        return 0

    targets.sort(key=lambda x: x[0])
    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    try:
        for layer_idx, fitq_m, mod in targets:
            pool_gpu = getattr(mod, "fitq_expert_pool", None)
            if not isinstance(pool_gpu, torch.Tensor):
                raise RuntimeError(
                    f"FITQ layer {layer_idx} missing fitq_expert_pool during reload"
                )
            old_ptr = int(pool_gpu.data_ptr())
            _reload_fitq_layer_inplace(
                manifest_path=fitq_m.manifest_path,
                layer_idx=layer_idx,
                tp_rank=tp_rank,
                tp_size=tp_size,
                hidden_size=fitq_m.hidden_size,
                intermediate_size_per_partition=fitq_m.intermediate_size,
                pool_gpu=pool_gpu,
            )
            if int(pool_gpu.data_ptr()) != old_ptr:
                raise RuntimeError(
                    f"FITQ pool pointer changed during in-place reload on layer {layer_idx}"
                )
    except Exception:
        for k, reader in list(_PREPACK_READERS.items()):
            if k[1] == tp_rank:
                reader.close()
        raise
    return len(targets)

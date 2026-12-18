# SPDX-License-Identifier: Apache-2.0
# Disk-offloaded Engram tables for DeepSeek-V4.1 on vLLM 0.35.0.
"""Disk-offloaded Engram embedding tables for DeepSeek-V4.1 (FP8 & MXFP4).

DeepSeek-V4.1's two Engram tables (`layers.1` and `layers.14`) live in giant
safetensors shards (~95 GiB each in FP8, ~49 GiB each in MXFP4). On hosts with
less RAM than the tables (e.g. 60 GiB RAM), neither `cpu_offload=True` nor
`safetensors.safe_open()` mmap of a 95 GiB file can succeed (Linux overcommit
refuses `mmap` with `ENOMEM`).

This module provides:
1. Zero-mmap safetensors header parsing (`iter_disk_engram_shard`) that yields
   0-row sentinel tensors carrying `(path, offset, shape, dtype)` for
   `*.engram.embed.{weight,scale}` while reading the tiny companion tensors in
   the same shard (`q_weight`, `k_weight`, `wkv.*`) with `os.pread`.
2. `DiskOffloadEngramTable`, which keeps open read-only file descriptors and
   gathers deduplicated, file-offset-sorted rows via `posix_fadvise(WILLNEED)`
   + `os.preadv` straight into pinned host buffers.
3. `DiskEngramStager`, invoked from `DeepseekV41ModelState.prepare_inputs()`
   outside CUDA graph capture/replay, which computes n-gram hashes once on GPU,
   pipelines `posix_fadvise` across all Engram layers, copies only unique rows
   to GPU, and decodes FP8 or MXFP4 straight into each layer's persistent
   `engram.staged_rows` buffer via upstream `_engram_lookup_kernel(SORTED=True)`.
"""

from __future__ import annotations

import json
import mmap
import os
import weakref
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

if TYPE_CHECKING:
    from .engram import Engram, NgramHashState

logger = init_logger(__name__)

_ENGRAM_EMBED_SUFFIXES = (
    ".engram.embed.weight",
    ".engram.embed.scale",
)
_ENGRAM_EMBED_EXACT = frozenset(
    ("engram.embed.weight", "engram.embed.scale")
)

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
if hasattr(torch, "float8_e8m0fnu"):
    _SAFETENSORS_DTYPES["F8_E8M0"] = torch.float8_e8m0fnu


@dataclass(frozen=True, slots=True)
class DiskEngramSource:
    """File location and layout of one contiguous Engram tensor on disk."""

    path: str
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype


def is_disk_engram_weight_name(name: str) -> bool:
    """Whether `name` is an Engram embedding table or scale in a checkpoint."""
    return name in _ENGRAM_EMBED_EXACT or name.endswith(_ENGRAM_EMBED_SUFFIXES)


def read_safetensors_header(path: str) -> tuple[dict[str, Any], int]:
    """Read a safetensors JSON header using plain file I/O (zero mmap)."""
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = int.from_bytes(header_len_bytes, "little")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return header, 8 + header_len


def has_disk_engram_tensors(path: str) -> bool:
    """Return True if safetensors file `path` holds any Engram table tensor."""
    header, _ = read_safetensors_header(path)
    return any(
        key != "__metadata__" and is_disk_engram_weight_name(key)
        for key in header
    )


def _pread_exact(fd: int, buf: Any, offset: int, expected: int) -> None:
    """Read `expected` bytes from `fd` at `offset` into buffer `buf`."""
    read = os.preadv(fd, (buf,), offset)
    if read == expected:
        return
    if read == 0:
        raise ValueError(
            f"Unexpected EOF reading {expected} bytes at offset {offset}"
        )
    mv = memoryview(buf)
    pos = read
    while pos < expected:
        n = os.preadv(fd, (mv[pos:],), offset + pos)
        if n == 0:
            raise ValueError(
                f"Unexpected EOF at offset {offset + pos} "
                f"(remaining {expected - pos} bytes)"
            )
        pos += n


def iter_disk_engram_shard(
    path: str,
    should_skip: Any = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate weights in a safetensors shard containing Engram tables without mmap.

    Engram table tensors (`*.engram.embed.{weight,scale}`) are yielded as 0-row
    sentinel tensors carrying `_disk_engram_source: DiskEngramSource`. All other
    tensors in the shard (e.g. `q_weight`, `k_weight`, `wkv.*`) are read via
    `os.preadv` for their exact byte ranges only.
    """
    header, data_base = read_safetensors_header(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if should_skip is not None and should_skip(name):
                continue
            dtype_str = meta["dtype"]
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(
                    f"Unsupported safetensors dtype {dtype_str!r} for {name} in {path}"
                )
            dtype = _SAFETENSORS_DTYPES[dtype_str]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = (int(x) for x in meta["data_offsets"])
            num_bytes = end - start
            file_offset = data_base + start

            if is_disk_engram_weight_name(name):
                if len(shape) != 2:
                    raise ValueError(
                        f"Expected 2-D Engram tensor for {name}, got shape {shape}"
                    )
                expected_bytes = shape[0] * shape[1] * dtype.itemsize
                if num_bytes != expected_bytes:
                    raise ValueError(
                        f"Byte size mismatch for {name}: header has {num_bytes}, "
                        f"expected {expected_bytes} for {shape} {dtype}"
                    )
                sentinel = torch.empty((0, shape[1]), dtype=dtype, device="cpu")
                sentinel._disk_engram_source = DiskEngramSource(  # type: ignore[attr-defined]
                    path=path,
                    offset=file_offset,
                    shape=shape,
                    dtype=dtype,
                )
                yield name, sentinel
            else:
                raw = torch.empty(num_bytes, dtype=torch.uint8, device="cpu")
                if num_bytes > 0:
                    _pread_exact(fd, raw.numpy(), file_offset, num_bytes)
                tensor = raw.view(dtype).reshape(shape)
                yield name, tensor
    finally:
        os.close(fd)


def _maps_entry(ptr: int) -> tuple[str, int]:
    """Return the file path and file offset backing `ptr` from `/proc/self/maps`."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(bound, 16) for bound in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - low + int(fields[2], 16)
    return "", 0


def _close_fds(fds: dict[str, int]) -> None:
    for fd in list(fds.values()):
        try:
            os.close(fd)
        except OSError:
            pass
    fds.clear()


class DiskOffloadEngramTable:
    """File-backed Engram weight + scale table (supports FP8 and MXFP4 packed)."""

    def __init__(
        self,
        *,
        num_embeddings: int,
        dim: int,
        block_size: int,
        packed_fp4: bool,
        head_start: int,
        part_n_hash_cols: int,
        n_hash_cols: int,
        vocab_start_idx: int,
        vocab_end_idx: int,
    ) -> None:
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.packed_fp4 = packed_fp4
        self.row_bytes = dim // 2 if packed_fp4 else dim
        self.scale_dim = dim // block_size
        self.head_start = head_start
        self.part_n_hash_cols = part_n_hash_cols
        self.n_hash_cols = n_hash_cols
        self.vocab_start_idx = vocab_start_idx
        self.vocab_end_idx = vocab_end_idx

        self._fds: dict[str, int] = {}
        self._finalizer = weakref.finalize(self, _close_fds, self._fds)
        # (fd, row0_file_offset, num_rows, row_bytes)
        self._weight_file: tuple[int, int, int, int] | None = None
        self._scale_file: tuple[int, int, int, int] | None = None

    @property
    def is_bound(self) -> bool:
        return self._weight_file is not None and self._scale_file is not None

    def close(self) -> None:
        self._finalizer()
        self._weight_file = None
        self._scale_file = None

    def _open_fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def bind_from_tensor(self, kind: str, loaded_weight: torch.Tensor) -> None:
        """Bind weight or scale plane from a sentinel or mmap-backed tensor."""
        if kind not in ("weight", "scale"):
            raise ValueError(f"Unknown Engram plane {kind!r}")
        source: DiskEngramSource | None = getattr(
            loaded_weight, "_disk_engram_source", None
        )
        if source is None:
            if not loaded_weight.is_contiguous():
                raise ValueError(
                    f"Engram disk_offload requires contiguous {kind} tensor"
                )
            path, offset = _maps_entry(loaded_weight.data_ptr())
            if not path or not os.path.isfile(path):
                raise ValueError(
                    f"Engram disk_offload {kind} tensor is not file-backed "
                    f"({path or 'anonymous'}); use lazy safetensors loading "
                    "(disable safetensors_load_strategy='eager' and "
                    "enable_multithread_load)."
                )
            source = DiskEngramSource(
                path=path,
                offset=offset,
                shape=tuple(loaded_weight.shape),
                dtype=loaded_weight.dtype,
            )

        if len(source.shape) != 2:
            raise ValueError(
                f"Expected 2-D Engram {kind} tensor, got shape {source.shape}"
            )
        num_rows, cols = source.shape
        if num_rows < self.vocab_end_idx:
            raise ValueError(
                f"Engram {kind} has {num_rows} rows, need >= {self.vocab_end_idx}"
            )

        if kind == "weight":
            expected_dtype = (
                torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn
            )
            if source.dtype != expected_dtype:
                raise ValueError(
                    f"Engram weight dtype {source.dtype} != expected {expected_dtype}"
                )
            if cols != self.row_bytes:
                raise ValueError(
                    f"Engram weight width {cols} != expected {self.row_bytes}"
                )
            fd = self._open_fd(source.path)
            self._weight_file = (fd, source.offset, num_rows, self.row_bytes)
        else:
            valid_scale_dtypes = (
                (torch.uint8, torch.float8_e8m0fnu)
                if hasattr(torch, "float8_e8m0fnu")
                else (torch.uint8,)
            )
            if source.dtype not in valid_scale_dtypes:
                raise ValueError(
                    f"Engram scale dtype {source.dtype} not in {valid_scale_dtypes}"
                )
            if cols != self.scale_dim:
                raise ValueError(
                    f"Engram scale width {cols} != expected {self.scale_dim}"
                )
            fd = self._open_fd(source.path)
            self._scale_file = (fd, source.offset, num_rows, self.scale_dim)

        logger.info_once(
            "Bound disk-offloaded Engram %s (%s): %d rows x %d B @ %s+%d",
            kind,
            "mxfp4" if self.packed_fp4 else "fp8",
            num_rows,
            cols,
            source.path,
            source.offset,
        )

    def prepare_unique_plan(
        self, local_ids: torch.Tensor
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Deduplicate and sort owned hash IDs for `local_ids: [num_tokens, local_heads]`.

        Returns:
          unique_ids_np: 1-D int64 numpy array of sorted distinct owned global row IDs.
          row_map: 1-D int32 CPU tensor of length `local_ids.numel()` mapping each
            slot to its index in `unique_ids_np` (or `-1` if dead/unowned).
        """
        flat = local_ids.reshape(-1)
        num_rows = flat.numel()
        owned = (flat >= self.vocab_start_idx) & (flat < self.vocab_end_idx)
        # Mask out any padded local heads beyond n_hash_cols.
        valid_heads = min(self.part_n_hash_cols, self.n_hash_cols - self.head_start)
        if valid_heads < self.part_n_hash_cols:
            head_mask = (
                torch.arange(self.part_n_hash_cols, dtype=torch.int32) < valid_heads
            )
            owned = owned & head_mask.repeat(local_ids.shape[0])

        owned_ids = flat[owned]
        if owned_ids.numel() == 0:
            return np.empty(0, dtype=np.int64), torch.full(
                (num_rows,), -1, dtype=torch.int32
            )

        unique_ids, inverse = torch.unique(
            owned_ids.to(torch.int64), sorted=True, return_inverse=True
        )
        row_map = torch.full((num_rows,), -1, dtype=torch.int32)
        row_map[owned] = inverse.to(torch.int32)
        return unique_ids.numpy(), row_map

    def advise_rows(self, unique_ids_np: np.ndarray) -> None:
        """Issue coalesced `posix_fadvise(WILLNEED)` for weight and scale planes."""
        if unique_ids_np.size == 0 or not self.is_bound:
            return
        assert self._weight_file is not None and self._scale_file is not None
        page = mmap.PAGESIZE
        for fd, base_offset, _, row_bytes in (self._weight_file, self._scale_file):
            starts = base_offset + unique_ids_np * row_bytes
            first = starts // page
            last = (starts + row_bytes - 1) // page
            if first.size == 1:
                os.posix_fadvise(
                    fd,
                    int(first[0]) * page,
                    int(last[0] - first[0] + 1) * page,
                    os.POSIX_FADV_WILLNEED,
                )
                continue
            # Coalesce contiguous or overlapping page ranges.
            breaks = np.empty(first.size, dtype=np.bool_)
            breaks[0] = True
            breaks[1:] = first[1:] > (last[:-1] + 1)
            run_starts = np.flatnonzero(breaks)
            run_ends = np.empty_like(run_starts)
            run_ends[:-1] = run_starts[1:] - 1
            run_ends[-1] = first.size - 1
            for lo_idx, hi_idx in zip(run_starts.tolist(), run_ends.tolist()):
                lo_page = int(first[lo_idx])
                hi_page = int(last[hi_idx])
                os.posix_fadvise(
                    fd,
                    lo_page * page,
                    (hi_page - lo_page + 1) * page,
                    os.POSIX_FADV_WILLNEED,
                )

    def read_unique_rows(
        self,
        unique_ids_np: np.ndarray,
        weight_dst: torch.Tensor,
        scale_dst: torch.Tensor,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        """Read `unique_ids_np` weight and scale rows into preallocated uint8 tensors."""
        count = int(unique_ids_np.size)
        if count == 0:
            return
        if not self.is_bound:
            weight_dst[:count].zero_()
            scale_dst[:count].zero_()
            return
        assert self._weight_file is not None and self._scale_file is not None
        w_fd, w_base, _, w_bytes = self._weight_file
        s_fd, s_base, _, s_bytes = self._scale_file
        w_offsets = w_base + unique_ids_np * w_bytes
        s_offsets = s_base + unique_ids_np * s_bytes
        w_np = weight_dst[:count].numpy()
        s_np = scale_dst[:count].numpy()

        def _read_slice(lo: int, hi: int) -> None:
            for i in range(lo, hi):
                _pread_exact(w_fd, w_np[i], int(w_offsets[i]), w_bytes)
                _pread_exact(s_fd, s_np[i], int(s_offsets[i]), s_bytes)

        if executor is None or count < 32:
            _read_slice(0, count)
            return

        workers = executor._max_workers
        chunk = (count + workers - 1) // workers
        futures = [
            executor.submit(_read_slice, start, min(start + chunk, count))
            for start in range(0, count, chunk)
        ]
        for fut in futures:
            fut.result()


def decode_engram_rows_cpu(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    row_map: torch.Tensor,
    *,
    dim: int,
    block_size: int = 32,
    packed_fp4: bool = False,
) -> torch.Tensor:
    """Exact CPU reference decoder matching `_engram_lookup_kernel` (FP8 & MXFP4)."""
    num_rows = row_map.numel()
    out = torch.zeros((num_rows, dim), dtype=torch.bfloat16)
    valid_mask = row_map >= 0
    if not valid_mask.any():
        return out
    idx = row_map[valid_mask].long()
    w = weight_u8[idx]
    s = scale_u8[idx]
    # ue8m0 exponent byte -> float32 power of 2
    s_f32 = (s.to(torch.int32) << 23).view(torch.float32)
    s_f32 = s_f32.repeat_interleave(block_size, dim=1)

    if packed_fp4:
        b = w.to(torch.int32)
        lo = b & 0xF
        hi = (b >> 4) & 0xF
        nib = torch.stack((lo, hi), dim=-1).reshape(-1, dim)
        e = (nib & 0x7) >> 1
        m = (nib & 0x1).to(torch.float32)
        pow2 = ((e - 2 + 127) << 23).view(torch.float32)
        mag = torch.where(e == 0, m * 0.5, (2.0 + m) * pow2)
        decoded = torch.where((nib & 0x8) != 0, -mag, mag)
    else:
        code = w.to(torch.int32)
        magnitude = code & 0x7F
        normal = ((magnitude << 20) + (120 << 23)).view(torch.float32)
        subnormal = (magnitude & 7).to(torch.float32) * 0.001953125
        decoded = torch.where(magnitude < 8, subnormal, normal)
        decoded = torch.where((code & 0x80) != 0, -decoded, decoded)

    out[valid_mask] = (decoded * s_f32).to(torch.bfloat16)
    return out


class DiskEngramStager:
    """Coordinates host disk reads and GPU decode into `Engram.staged_rows`.

    Runs in `DeepseekV41ModelState.prepare_inputs()` before model forward /
    FULL CUDA graph replay so the graph only reads fixed-address GPU buffers.
    """

    def __init__(
        self,
        engram_hash: "NgramHashState",
        engrams: list["Engram"],
        max_tokens: int,
        device: torch.device,
    ) -> None:
        if not engrams:
            raise ValueError("DiskEngramStager requires at least one Engram layer")
        self.engram_hash = engram_hash
        self.engrams = sorted(engrams, key=lambda e: e.layer_hash_index)
        self.max_tokens = max_tokens
        self.device = device
        self._pin_memory = (
            device.type == "cuda" and current_platform.is_pin_memory_available()
        )
        first_emb = self.engrams[0].embed_tokens
        self.num_layers = len(self.engrams)
        self.head_start = first_emb.head_start
        self.part_n_hash_cols = first_emb.part_n_hash_cols
        self.n_hash_cols = first_emb.n_hash_cols
        self.dim = first_emb.dim
        self.block_size = first_emb.block_size
        self.packed_fp4 = first_emb.packed_fp4
        self.row_bytes = first_emb.row_bytes
        self.scale_dim = first_emb.dim // first_emb.block_size
        self.max_rows = max_tokens * self.part_n_hash_cols

        for e in self.engrams:
            emb = e.embed_tokens
            assert emb.disk_offload and emb._disk_table is not None
            assert emb.head_start == self.head_start
            assert emb.part_n_hash_cols == self.part_n_hash_cols
            assert emb.dim == self.dim and emb.packed_fp4 == self.packed_fp4

        self._host_ids = torch.empty(
            (max_tokens, self.num_layers, self.part_n_hash_cols),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self._pin_memory,
        )
        self._host_weight = [
            torch.empty(
                (self.max_rows, self.row_bytes),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._pin_memory,
            )
            for _ in range(self.num_layers)
        ]
        self._host_scale = [
            torch.empty(
                (self.max_rows, self.scale_dim),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._pin_memory,
            )
            for _ in range(self.num_layers)
        ]
        self._host_row_map = [
            torch.empty(
                (self.max_rows,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self._pin_memory,
            )
            for _ in range(self.num_layers)
        ]

        # Shared GPU staging buffers (one layer decoded at a time into its own
        # persistent `engram.staged_rows`).
        self._gpu_weight = torch.empty(
            (self.max_rows, self.row_bytes), dtype=torch.uint8, device=device
        )
        self._gpu_scale = torch.empty(
            (self.max_rows, self.scale_dim), dtype=torch.uint8, device=device
        )
        self._gpu_row_idx = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=device
        )
        self._gpu_dst_idx = torch.arange(
            self.max_rows, dtype=torch.int32, device=device
        )

        io_threads = int(os.environ.get("VLLM_DSV41_ENGRAM_IO_THREADS", "0"))
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="engram-io")
            if io_threads > 1
            else None
        )
        if self._executor is not None:
            weakref.finalize(self, self._executor.shutdown, False)

    def zero_staging(self, num_tokens: int) -> None:
        if num_tokens <= 0:
            return
        for engram in self.engrams:
            engram.staged_rows[:num_tokens].zero_()

    def _decode_to_staged_rows(
        self,
        engram: "Engram",
        num_tokens: int,
        num_unique: int,
        host_w: torch.Tensor,
        host_s: torch.Tensor,
        host_map: torch.Tensor,
    ) -> None:
        num_rows = num_tokens * self.part_n_hash_cols
        out = engram.staged_rows[:num_tokens]
        if num_unique == 0:
            out.zero_()
            return

        if self.device.type != "cuda":
            decoded = decode_engram_rows_cpu(
                host_w[:num_unique],
                host_s[:num_unique],
                host_map[:num_rows],
                dim=self.dim,
                block_size=self.block_size,
                packed_fp4=self.packed_fp4,
            )
            out.copy_(decoded.view(num_tokens, self.part_n_hash_cols, self.dim))
            return

        from .engram import _engram_lookup_kernel

        non_blocking = self._pin_memory
        gpu_w = self._gpu_weight[:num_unique]
        gpu_s = self._gpu_scale[:num_unique]
        gpu_ids = self._gpu_row_idx[:num_rows]
        gpu_w.copy_(host_w[:num_unique], non_blocking=non_blocking)
        gpu_s.copy_(host_s[:num_unique], non_blocking=non_blocking)
        gpu_ids.copy_(host_map[:num_rows], non_blocking=non_blocking)

        software_fp8 = (
            not self.packed_fp4 and not current_platform.has_device_capability(89)
        )
        weight_arg = (
            gpu_w
            if (self.packed_fp4 or software_fp8)
            else gpu_w.view(torch.float8_e4m3fn)
        )
        max_grid = engram.embed_tokens._num_sms
        block_r = 128 if num_rows >= 128 * max_grid else 16
        grid = min(triton.cdiv(num_rows, block_r), max_grid)
        _engram_lookup_kernel[(grid,)](
            weight_arg,
            gpu_s,
            gpu_ids,
            self._gpu_dst_idx[:num_rows],
            out,
            0,
            num_unique,
            num_rows,
            0,
            0,
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.part_n_hash_cols,
            TOTAL_HEADS=self.n_hash_cols,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=block_r,
            GRID=grid,
            SORTED=True,
            PACKED=False,
            OUT_STRIDE=out.stride(0),
            PEER_ROWS=0,
            PACKED_FP4=self.packed_fp4,
            SOFTWARE_FP8=software_fp8,
            WORD=tl.uint8,
            num_warps=8 if block_r == 128 else 4,
        )

    def stage_step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        *,
        num_tokens: int,
        num_tokens_after_padding: int,
        num_reqs: int,
    ) -> None:
        """Compute n-gram hashes and stage all Engram layers' BF16 rows on GPU."""
        if num_tokens_after_padding > self.max_tokens:
            raise ValueError(
                f"Batch tokens {num_tokens_after_padding} exceed Engram staging "
                f"capacity {self.max_tokens}"
            )
        if (
            num_tokens <= 0
            or num_reqs <= 0
            or not self.engram_hash.ensure_cache()
        ):
            self.zero_staging(num_tokens_after_padding)
            return

        from .mm_preprocess import image_sentinel_mask

        real_ids = input_ids[:num_tokens]
        real_pos = positions[:num_tokens]
        real_qsl = query_start_loc[: num_reqs + 1]
        real_lb = lookback_token_ids[:num_reqs]

        image_mask = image_sentinel_mask(real_ids)
        hashes = self.engram_hash(
            real_ids,
            real_pos,
            real_qsl,
            image_mask,
            real_lb,
            image_sentinel_mask(real_lb),
        )
        # Slice only this TP rank's heads across all Engram layers.
        head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        local_slice = hashes[:, :, self.head_start : head_end]
        local_width = head_end - self.head_start

        host_ids = self._host_ids[:num_tokens]
        if local_width < self.part_n_hash_cols:
            host_ids[:, :, local_width:].fill_(-1)
        if self.device.type == "cuda":
            if self._pin_memory:
                host_ids[:, :, :local_width].copy_(local_slice, non_blocking=True)
            else:
                with gpu_sync_allowed():
                    host_ids[:, :, :local_width].copy_(local_slice)
            with gpu_sync_allowed():
                torch.accelerator.current_stream().synchronize()
        else:
            host_ids[:, :, :local_width].copy_(local_slice)

        # Phase 1: Deduplicate and queue posix_fadvise across ALL layers first
        # so NVMe pipelines L1 and L14 page reads concurrently.
        plans: list[tuple[np.ndarray, torch.Tensor]] = []
        for idx, engram in enumerate(self.engrams):
            table = engram.embed_tokens._disk_table
            assert table is not None
            unique_ids_np, row_map = table.prepare_unique_plan(host_ids[:, idx, :])
            table.advise_rows(unique_ids_np)
            plans.append((unique_ids_np, row_map))

        # Phase 2 & 3: Read unique rows per layer, copy H2D, decode into
        # persistent `engram.staged_rows[:num_tokens]`.
        num_rows = num_tokens * self.part_n_hash_cols
        for idx, engram in enumerate(self.engrams):
            table = engram.embed_tokens._disk_table
            assert table is not None
            unique_ids_np, row_map = plans[idx]
            num_unique = int(unique_ids_np.size)
            host_w = self._host_weight[idx]
            host_s = self._host_scale[idx]
            host_map = self._host_row_map[idx]
            if num_unique > 0:
                table.read_unique_rows(
                    unique_ids_np, host_w, host_s, executor=self._executor
                )
                host_map[:num_rows].copy_(row_map)
            self._decode_to_staged_rows(
                engram, num_tokens, num_unique, host_w, host_s, host_map
            )
            if num_tokens_after_padding > num_tokens:
                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()

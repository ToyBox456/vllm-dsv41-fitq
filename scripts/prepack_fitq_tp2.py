#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline TP-sharded prepacker for DeepSeek-V4.1 FITQ t3 layers.

Converts unsharded `<fitq_dir>/layer_XX.bin` + `signs.bin` + `manifest.json`
into contiguous, 4096-byte-aligned per-rank binary pools under
`<fitq_dir>/prepacked_tp{tp_size}/`:

  - `rank{r}.bin`      : concatenated 4096-aligned layer GPU pools (O_DIRECT ready)
  - `rank{r}_meta.npz` : tiny per-layer offsets, meta, units, shared_gu_sign arrays
  - `index.json`       : schema, offsets, code_names table, and per-layer SHA-256

At vLLM startup, `dsv41_fitq_moe.py` streams `rank{r}.bin` straight into VRAM
via O_DIRECT + pinned double-buffered async H2D, eliminating ~120k Python
seek+read calls, duplicate cross-rank reads, NumPy slicing, and triple CPU copies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

# Must match dsv41_fitq_moe._FITQ_CODE_W
_FITQ_CODE_W: dict[str, tuple[int, int]] = {
    "t2": (16, 32347),
    "t2p5": (20, 32347),
    "t3": (24, 32347),
    "t3p5": (28, 5376),
    "t4": (32, 7296),
    "t5": (40, 29312),
    "t6": (48, 28800),
}

_ALIGN_POOL = 16
_ALIGN_DISK = 4096


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _extract_sign_slice(words_u32: np.ndarray, start: int, stop: int) -> np.ndarray:
    assert start % 32 == 0 and stop % 32 == 0
    return np.ascontiguousarray(words_u32[start // 32 : stop // 32].view(np.int32))


def _concat_sign_slices(
    words_u32: np.ndarray, slices: list[tuple[int, int]]
) -> np.ndarray:
    parts = [words_u32[a // 32 : b // 32] for a, b in slices]
    return np.ascontiguousarray(np.concatenate(parts, axis=0).view(np.int32))


def _view_part(buf: memoryview, rel_off: int, length: int, dtype) -> np.ndarray:
    return np.frombuffer(buf, dtype=dtype, count=length // np.dtype(dtype).itemsize, offset=rel_off)


def _pack_layer_rank(
    layer_mv: memoryview,
    signs_mv: memoryview,
    signs_tensors: dict[str, Any],
    l_meta: dict[str, Any],
    tp_rank: int,
    tp_size: int,
    D: int,
    I_loc: int,
    code_to_idx: dict[str, int],
) -> tuple[bytearray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[str], list[str]]:
    """Build exact byte-for-byte pool and metadata for one (layer, tp_rank)."""
    n_fitq = int(l_meta["n_fitq"])
    I_full = I_loc * tp_size
    i0 = tp_rank * I_loc
    i1 = i0 + I_loc

    shared_gu_sign_name = l_meta["shared_gu_sign_in"]
    gu_si_info = signs_tensors[shared_gu_sign_name]
    shared_gu_rot_in = int(gu_si_info["block"])
    si_off, si_len = gu_si_info["parts"]["bits"]
    shared_gu_sign = np.ascontiguousarray(
        _view_part(signs_mv, si_off, si_len, np.int32)
    )

    # First pass: compute exact pool byte size so we allocate a single buffer.
    cur_off = 0

    def _plan(nbytes: int) -> int:
        nonlocal cur_off
        cur_off = _align(cur_off, _ALIGN_POOL)
        off = cur_off
        cur_off += nbytes
        return off

    offsets_host = np.zeros((n_fitq, 2, 4), dtype=np.int64)
    meta_host = np.zeros((n_fitq, 2, 6), dtype=np.int64)
    units_host = np.zeros((n_fitq, 2), dtype=np.float32)

    gu_codes_set: set[str] = set()
    dn_codes_set: set[str] = set()

    for e_idx, exp_rec in enumerate(l_meta["experts"]):
        assert int(exp_rec["local_cold_idx"]) == e_idx
        gu_t = exp_rec["gate_up"]
        dn_t = exp_rec["down"]
        gu_code = str(gu_t["code"])
        dn_code = str(dn_t["code"])
        gu_w, gu_c256 = _FITQ_CODE_W[gu_code]
        dn_w, dn_c256 = _FITQ_CODE_W[dn_code]
        gu_codes_set.add(gu_code)
        dn_codes_set.add(dn_code)

        gu_rot_in = int(gu_t["rot_in"])
        gu_rot_out = int(gu_t["rot_out"])
        dn_rot_in = int(dn_t["rot_in"])
        dn_rot_out = int(dn_t["rot_out"])
        assert gu_rot_in == shared_gu_rot_in
        if tp_size > 1:
            assert I_loc % gu_rot_out == 0 and I_loc % dn_rot_in == 0

        gu_st_bytes = ((2 * I_loc) // 16) * (D // 16) * gu_w * 4
        gu_sr_bytes = (2 * I_loc) * 2
        gu_os_bytes = ((2 * I_loc) // 32) * 4 if tp_size > 1 else int(gu_t["parts"]["out_signs"][1])

        dn_st_bytes = (D // 16) * (I_loc // 16) * dn_w * 4
        dn_sr_bytes = D * 2
        dn_si_bytes = (I_loc // 32) * 4 if tp_size > 1 else int(signs_tensors[dn_t["sign_in"]]["parts"]["bits"][1])
        dn_os_bytes = int(dn_t["parts"]["out_signs"][1])

        offsets_host[e_idx, 0, 0] = _plan(gu_st_bytes)
        offsets_host[e_idx, 0, 1] = _plan(gu_sr_bytes)
        offsets_host[e_idx, 0, 2] = -2
        offsets_host[e_idx, 0, 3] = _plan(gu_os_bytes)

        offsets_host[e_idx, 1, 0] = _plan(dn_st_bytes)
        offsets_host[e_idx, 1, 1] = _plan(dn_sr_bytes)
        offsets_host[e_idx, 1, 2] = _plan(dn_si_bytes)
        offsets_host[e_idx, 1, 3] = _plan(dn_os_bytes)

        meta_host[e_idx, 0] = [code_to_idx[gu_code], D, 2 * I_loc, gu_rot_in, gu_rot_out, gu_c256]
        meta_host[e_idx, 1] = [code_to_idx[dn_code], I_loc, D, dn_rot_in, dn_rot_out, dn_c256]
        units_host[e_idx, 0] = float(gu_t["unit"])
        units_host[e_idx, 1] = float(dn_t["unit"])

    pool_nbytes = cur_off
    disk_nbytes = _align(pool_nbytes, _ALIGN_DISK)
    pool_buf = bytearray(disk_nbytes)
    pool_mv = memoryview(pool_buf)

    def _put(off: int, arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(arr).view(np.uint8).ravel()
        pool_mv[off : off + raw.nbytes] = raw

    # Second pass: copy sliced tensors directly into pool_buf.
    for e_idx, exp_rec in enumerate(l_meta["experts"]):
        gu_t = exp_rec["gate_up"]
        dn_t = exp_rec["down"]
        gu_w = _FITQ_CODE_W[str(gu_t["code"])][0]
        dn_w = _FITQ_CODE_W[str(dn_t["code"])][0]

        gu_st = _view_part(layer_mv, *gu_t["parts"]["streams"], np.uint32).reshape(
            (2 * I_full) // 16, D // 16, gu_w
        )
        gu_sr = _view_part(layer_mv, *gu_t["parts"]["s_row"], np.float16).reshape(2 * I_full)
        gu_os = _view_part(layer_mv, *gu_t["parts"]["out_signs"], np.uint32)

        if tp_size == 1:
            gu_st_sl = gu_st
            gu_sr_sl = gu_sr
            gu_os_sl = gu_os
        else:
            g_sl = slice(i0 // 16, i1 // 16)
            u_sl = slice((I_full + i0) // 16, (I_full + i1) // 16)
            gu_st_sl = np.concatenate([gu_st[g_sl], gu_st[u_sl]], axis=0)
            gu_sr_sl = np.concatenate([gu_sr[i0:i1], gu_sr[I_full + i0 : I_full + i1]], axis=0)
            gu_os_sl = _concat_sign_slices(gu_os, [(i0, i1), (I_full + i0, I_full + i1)])

        _put(int(offsets_host[e_idx, 0, 0]), gu_st_sl)
        _put(int(offsets_host[e_idx, 0, 1]), gu_sr_sl)
        _put(int(offsets_host[e_idx, 0, 3]), gu_os_sl)

        dn_st = _view_part(layer_mv, *dn_t["parts"]["streams"], np.uint32).reshape(
            D // 16, I_full // 16, dn_w
        )
        dn_sr = _view_part(layer_mv, *dn_t["parts"]["s_row"], np.float16).reshape(D)
        dn_os = _view_part(layer_mv, *dn_t["parts"]["out_signs"], np.uint32)
        dn_si_info = signs_tensors[dn_t["sign_in"]]
        dn_si_full = _view_part(signs_mv, *dn_si_info["parts"]["bits"], np.uint32)

        if tp_size == 1:
            dn_st_sl = dn_st
            dn_si_sl = dn_si_full
        else:
            dn_st_sl = dn_st[:, i0 // 16 : i1 // 16, :]
            dn_si_sl = _extract_sign_slice(dn_si_full, i0, i1)

        _put(int(offsets_host[e_idx, 1, 0]), dn_st_sl)
        _put(int(offsets_host[e_idx, 1, 1]), dn_sr)
        _put(int(offsets_host[e_idx, 1, 2]), dn_si_sl)
        _put(int(offsets_host[e_idx, 1, 3]), dn_os)

    return (
        pool_buf,
        pool_nbytes,
        shared_gu_sign,
        offsets_host,
        meta_host,
        units_host,
        shared_gu_rot_in,
        sorted(gu_codes_set),
        sorted(dn_codes_set),
    )


def prepack_fitq(
    manifest_path: Path,
    hidden_size: int,
    intermediate_size: int,
    tp_size: int = 2,
    out_dir: Path | None = None,
    compute_sha256: bool = True,
) -> Path:
    manifest_path = manifest_path.resolve()
    fitq_dir = manifest_path.parent
    if out_dir is None:
        out_dir = fitq_dir / f"prepacked_tp{tp_size}"
    out_dir.mkdir(parents=True, exist_ok=True)

    assert intermediate_size % tp_size == 0
    I_loc = intermediate_size // tp_size
    assert I_loc % 16 == 0 and hidden_size % 16 == 0

    t_start = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    signs_tensors = manifest["signs_tensors"]
    signs_bytes = (fitq_dir / manifest["signs_file"]).read_bytes()
    signs_mv = memoryview(signs_bytes)

    # Collect sorted code names across all layers
    code_names_set: set[str] = set()
    fitq_layer_ids: list[int] = []
    for k, l_meta in manifest["layers"].items():
        if int(l_meta["n_fitq"]) > 0:
            fitq_layer_ids.append(int(k))
            for exp_rec in l_meta["experts"]:
                code_names_set.add(str(exp_rec["gate_up"]["code"]))
                code_names_set.add(str(exp_rec["down"]["code"]))
    fitq_layer_ids.sort()
    code_names = sorted(code_names_set)
    code_to_idx = {c: i for i, c in enumerate(code_names)}

    rank_files = [
        open(out_dir / f"rank{r}.bin.tmp", "wb") for r in range(tp_size)
    ]
    rank_offsets = [0] * tp_size
    rank_pool_totals = [0] * tp_size
    rank_meta_arrays: list[dict[str, np.ndarray]] = [{} for _ in range(tp_size)]
    rank_layer_info: list[dict[str, Any]] = [{} for _ in range(tp_size)]

    try:
        for idx_i, layer_idx in enumerate(fitq_layer_ids):
            t_l = time.perf_counter()
            l_meta = manifest["layers"][str(layer_idx)]
            layer_path = fitq_dir / l_meta["file"]

            with open(layer_path, "rb") as fl:
                mm = mmap.mmap(fl.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    layer_mv = memoryview(mm)
                    for r in range(tp_size):
                        (
                            pool_buf,
                            pool_nbytes,
                            shared_gu_sign,
                            offsets_host,
                            meta_host,
                            units_host,
                            shared_gu_rot_in,
                            gu_codes,
                            dn_codes,
                        ) = _pack_layer_rank(
                            layer_mv=layer_mv,
                            signs_mv=signs_mv,
                            signs_tensors=signs_tensors,
                            l_meta=l_meta,
                            tp_rank=r,
                            tp_size=tp_size,
                            D=hidden_size,
                            I_loc=I_loc,
                            code_to_idx=code_to_idx,
                        )
                        disk_nbytes = len(pool_buf)
                        sha_hex = (
                            hashlib.sha256(memoryview(pool_buf)[:pool_nbytes]).hexdigest()
                            if compute_sha256
                            else ""
                        )

                        f_out = rank_files[r]
                        file_off = rank_offsets[r]
                        assert file_off % _ALIGN_DISK == 0
                        f_out.write(pool_buf)
                        f_out.flush()
                        if hasattr(os, "posix_fadvise"):
                            try:
                                os.fdatasync(f_out.fileno())
                                os.posix_fadvise(
                                    f_out.fileno(),
                                    file_off,
                                    disk_nbytes,
                                    os.POSIX_FADV_DONTNEED,
                                )
                            except OSError:
                                pass

                        rank_offsets[r] += disk_nbytes
                        rank_pool_totals[r] += pool_nbytes

                        pfx = f"L{layer_idx}_"
                        rank_meta_arrays[r][f"{pfx}shared_gu_sign"] = shared_gu_sign
                        rank_meta_arrays[r][f"{pfx}offsets"] = offsets_host
                        rank_meta_arrays[r][f"{pfx}meta"] = meta_host
                        rank_meta_arrays[r][f"{pfx}units"] = units_host

                        rank_layer_info[r][str(layer_idx)] = {
                            "offset": file_off,
                            "pool_nbytes": pool_nbytes,
                            "disk_nbytes": disk_nbytes,
                            "n_fp4": int(l_meta["n_fp4"]),
                            "n_fitq": int(l_meta["n_fitq"]),
                            "shared_gu_rot_in": shared_gu_rot_in,
                            "gu_codes": gu_codes,
                            "dn_codes": dn_codes,
                            "pool_sha256": sha_hex,
                        }
                        del pool_buf
                    layer_mv.release()
                finally:
                    mm.close()
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(fl.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass

            dt_l = time.perf_counter() - t_l
            print(
                f"  [{idx_i + 1:2d}/{len(fitq_layer_ids)}] layer {layer_idx:2d}: "
                f"n_fitq={l_meta['n_fitq']:3d} "
                f"rank_pool={rank_layer_info[0][str(layer_idx)]['pool_nbytes'] / (1024**3):.2f} GiB/rank "
                f"({dt_l:.2f}s)",
                flush=True,
            )
    finally:
        for f in rank_files:
            f.close()

    for r in range(tp_size):
        os.replace(out_dir / f"rank{r}.bin.tmp", out_dir / f"rank{r}.bin")
        meta_tmp = out_dir / f"rank{r}_meta.tmp.npz"
        np.savez(meta_tmp, **rank_meta_arrays[r])
        os.replace(meta_tmp, out_dir / f"rank{r}_meta.npz")

    index_data = {
        "format": "fitq_prepacked_v1",
        "tp_size": tp_size,
        "hidden_size": hidden_size,
        "intermediate_size_per_partition": I_loc,
        "align": _ALIGN_DISK,
        "source_total_fitq_experts": int(manifest.get("total_fitq_experts", 0)),
        "source_total_fitq_bytes": int(manifest.get("total_fitq_bytes", 0)),
        "code_names": code_names,
        "ranks": {
            str(r): {
                "bin": f"rank{r}.bin",
                "meta": f"rank{r}_meta.npz",
                "total_pool_bytes": rank_pool_totals[r],
                "total_disk_bytes": rank_offsets[r],
                "layers": rank_layer_info[r],
            }
            for r in range(tp_size)
        },
    }
    idx_tmp = out_dir / "index.json.tmp"
    idx_tmp.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    os.replace(idx_tmp, out_dir / "index.json")

    elapsed = time.perf_counter() - t_start
    total_gb = sum(rank_offsets) / (1024**3)
    print(
        f"[DONE] Prepacked {len(fitq_layer_ids)} layers x TP={tp_size} "
        f"({total_gb:.2f} GiB total) to {out_dir} in {elapsed:.1f}s",
        flush=True,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepack FITQ t3 layers per TP rank.")
    ap.add_argument("--model-dir", type=Path, help="Model directory containing config.json")
    ap.add_argument("--manifest", type=Path, help="Explicit fitq manifest.json path")
    ap.add_argument("--hidden-size", type=int, default=0)
    ap.add_argument("--intermediate-size", type=int, default=0)
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-sha256", action="store_true")
    args = ap.parse_args()

    manifest_path = args.manifest
    hidden_size = args.hidden_size
    intermediate_size = args.intermediate_size
    if args.model_dir is not None:
        cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        if not hidden_size:
            hidden_size = int(tc["hidden_size"])
        if not intermediate_size:
            intermediate_size = int(tc["moe_intermediate_size"])
        if manifest_path is None:
            manifest_path = args.model_dir / tc["fitq_hybrid_experts"]["manifest"]

    if manifest_path is None or not hidden_size or not intermediate_size:
        ap.error("Provide --model-dir or (--manifest, --hidden-size, --intermediate-size)")

    prepack_fitq(
        manifest_path=manifest_path,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        tp_size=args.tp_size,
        out_dir=args.out_dir,
        compute_sha256=not args.no_sha256,
    )


if __name__ == "__main__":
    main()

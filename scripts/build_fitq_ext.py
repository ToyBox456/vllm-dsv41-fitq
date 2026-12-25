#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the FITQ CUDA extension (_fitq_C.so) from a local fitq_csrc directory.

By default, applies the Apache-2.0 SM80 Trellis optimization patch
(`scripts/patch_fitq_csrc.py`: uint4 vec8 combine + pipelined chunk=8 tail +
deterministic 2-way Split-K on gate_up) to the temporary build copy of
`moe_fused.cu` without modifying the user's `--src` tree.

Requires PyTorch with CUDA headers, nvcc matching the PyTorch CUDA major/minor
version, a C++20 compiler, and Ninja. No visible GPU is required at build time.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_SOURCES = [
    "module.cpp",
    "engram_fetch.cpp",
    "dequant.cu",
    "gemm_a8.cu",
    "gemv_a8.cu",
    "had_quant.cu",
    "lookup.cu",
    "moe_fused.cu",
]

COMPAT_HEADER = """\
#pragma once
// glibc >= 2.42 + CUDA 13 compatibility shim for math.h rsqrt/rsqrtf noexcept mismatch.
#include <math.h>
"""


def _needs_glibc242_compat() -> bool:
    try:
        out = subprocess.check_output(["ldd", "--version"], text=True, stderr=subprocess.STDOUT)
        first = out.splitlines()[0] if out else ""
        ver_str = first.split()[-1]
        parts = tuple(int(x) for x in ver_str.split(".")[:2])
        return parts >= (2, 42)
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Build _fitq_C.so from fitq_csrc")
    ap.add_argument("--src", required=True, help="Directory containing fitq_csrc (*.cu, *.cuh, *.cpp, ops.h)")
    ap.add_argument("--out", required=True, help="Output file path for _fitq_C.so")
    ap.add_argument("--arch", default=os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0"),
                    help="TORCH_CUDA_ARCH_LIST (default: 8.0)")
    ap.add_argument("--max-jobs", type=int, default=int(os.environ.get("MAX_JOBS", "4")))
    ap.add_argument("--no-trellis-opt", action="store_true",
                    help="Build stock moe_fused.cu without applying SM80 Trellis optimizations")
    args = ap.parse_args()

    src_dir = Path(args.src).resolve()
    out_path = Path(args.out).resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"ERROR: --src directory not found: {src_dir}")

    missing = [f for f in REQUIRED_SOURCES if not (src_dir / f).is_file()]
    if missing:
        raise SystemExit(f"ERROR: missing source files in {src_dir}: {missing}")

    with tempfile.TemporaryDirectory(prefix="fitq_c_build_") as tmp:
        work = Path(tmp)
        for item in src_dir.iterdir():
            if item.is_file() and item.suffix in {".cu", ".cuh", ".cpp", ".h", ".hpp"}:
                shutil.copy2(item, work / item.name)

        if not args.no_trellis_opt:
            script_dir = Path(__file__).resolve().parent
            sys.path.insert(0, str(script_dir))
            from patch_fitq_csrc import patch_fitq_csrc

            patch_fitq_csrc(work)

        nvcc_flags = ["-O3", "-std=c++20", "--use_fast_math", "-lineinfo"]
        if _needs_glibc242_compat():
            compat_path = work / "compat_cuda13_glibc242.h"
            compat_path.write_text(COMPAT_HEADER, encoding="utf-8")
            nvcc_flags.extend(["-Xcompiler", f"-include,{compat_path}"])

        setup_py = work / "setup.py"
        setup_py.write_text(
            f"""\
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="_fitq_C",
    ext_modules=[
        CUDAExtension(
            name="_fitq_C",
            sources={REQUIRED_SOURCES!r},
            extra_compile_args={{
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": {nvcc_flags!r},
            }},
        )
    ],
    cmdclass={{"build_ext": BuildExtension}},
)
""",
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["TORCH_CUDA_ARCH_LIST"] = args.arch
        env["MAX_JOBS"] = str(max(1, args.max_jobs))
        env["CUDA_VISIBLE_DEVICES"] = ""

        subprocess.run(
            [sys.executable, str(setup_py), "build_ext", "--inplace"],
            cwd=str(work),
            env=env,
            check=True,
        )

        built = sorted(work.glob("_fitq_C*.so"))
        if not built:
            raise SystemExit("ERROR: build succeeded but no _fitq_C*.so artifact found")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built[0], out_path)
        print(f"Built {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MiB)")


if __name__ == "__main__":
    main()

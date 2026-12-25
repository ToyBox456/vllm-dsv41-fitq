#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for vLLM 0.35.0 DeepSeek-V4.1 SM80 patches.

Must run with `CUDA_VISIBLE_DEVICES=""` so it never touches GPUs or interferes
with running workstation GPU jobs (e.g. REAP calibration).
"""

from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file


def test_engram_config_validation() -> None:
    from vllm.config.engram import EngramConfig

    cfg = EngramConfig(disk_offload=True)
    # DeepSeek-V4.1 on CUDA should pass verify_model_config
    dsv41_mc = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=SimpleNamespace(engram_layer_ids=[1, 14]),
    )
    with patch("vllm.platforms.current_platform.is_cuda", return_value=True):
        cfg.verify_model_config(dsv41_mc)

    # dp_shared_memory must resolve to False when disk_offload=True
    p_cfg = SimpleNamespace(
        data_parallel_size=2,
        enable_elastic_ep=False,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
    )
    cfg.resolve_dp_shared_memory(p_cfg, dsv41_mc)
    assert cfg.dp_shared_memory is False, f"expected False, got {cfg.dp_shared_memory}"

    # Flash Engram must still reject disk_offload
    flash_mc = SimpleNamespace(
        architecture="HYV4FlashForCausalLM",
        hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
    )
    try:
        with patch("vllm.platforms.current_platform.is_cuda", return_value=True):
            cfg.verify_model_config(flash_mc)
        raise AssertionError("Flash Engram should reject disk_offload")
    except ValueError:
        pass

    # peer_group_size + disk_offload must be rejected
    cfg_peer = EngramConfig(
        disk_offload=True, peer_group_size=2, peer_group_store="/tmp/x"
    )
    try:
        with patch("vllm.platforms.current_platform.is_cuda", return_value=True):
            cfg_peer.verify_model_config(dsv41_mc)
        raise AssertionError("peer_group_size + disk_offload should be rejected")
    except ValueError:
        pass

    # embedding_across_dp + disk_offload must be rejected
    cfg_edp = EngramConfig(disk_offload=True, embedding_across_dp=True)
    try:
        cfg_edp.verify_parallel_config(p_cfg)
        raise AssertionError("embedding_across_dp + disk_offload should be rejected")
    except ValueError:
        pass

    print("[PASS] test_engram_config_validation")


def _run_synthetic_disk_engram_test(packed_fp4: bool) -> None:
    from vllm.models.deepseek_v41.common.disk_engram import (
        DiskOffloadEngramTable,
        decode_engram_rows_cpu,
        has_disk_engram_tensors,
        iter_disk_engram_shard,
    )

    dim = 256
    block_size = 32
    scale_dim = dim // block_size
    row_bytes = dim // 2 if packed_fp4 else dim
    num_embeddings = 1024
    # TP=2 split: rank 0 owns heads 0..11 (rows 0..511), rank 1 owns heads 12..23 (rows 512..1023)
    rng = torch.Generator().manual_seed(42 if not packed_fp4 else 99)
    raw_w_u8 = torch.randint(0, 256, (num_embeddings, row_bytes), dtype=torch.uint8, generator=rng)
    # Keep exponents in normal range (115..135) so BF16 outputs stay finite (no NaN/Inf)
    if not packed_fp4:
        # Avoid E4M3 NaN (0x7f / 0xff)
        raw_w_u8 = raw_w_u8.masked_fill((raw_w_u8 & 0x7F) == 0x7F, 0x38)
    raw_s_u8 = torch.randint(120, 132, (num_embeddings, scale_dim), dtype=torch.uint8, generator=rng)

    w_tensor = raw_w_u8 if packed_fp4 else raw_w_u8.view(torch.float8_e4m3fn)
    s_tensor = raw_s_u8.view(torch.float8_e8m0fnu)
    q_tensor = torch.randn((4, 64), dtype=torch.bfloat16, generator=rng)

    with tempfile.TemporaryDirectory() as td:
        shard_path = os.path.join(td, "model-00047-of-00048.safetensors")
        save_file(
            {
                "layers.1.engram.embed.weight": w_tensor,
                "layers.1.engram.embed.scale": s_tensor,
                "layers.1.engram.q_weight": q_tensor,
            },
            shard_path,
        )
        assert has_disk_engram_tensors(shard_path)

        yielded = dict(iter_disk_engram_shard(shard_path))
        assert set(yielded.keys()) == {
            "layers.1.engram.embed.weight",
            "layers.1.engram.embed.scale",
            "layers.1.engram.q_weight",
        }
        # Sentinel tensors must allocate 0 rows
        assert yielded["layers.1.engram.embed.weight"].shape == (0, row_bytes)
        assert yielded["layers.1.engram.embed.scale"].shape == (0, scale_dim)
        # Companion small tensor must match bit-for-bit
        assert torch.equal(yielded["layers.1.engram.q_weight"], q_tensor)

        # Bind TP=2 rank 0 and rank 1 tables
        for tp_rank, (h_start, v_start, v_end) in enumerate(
            [(0, 0, 512), (12, 512, 1024)]
        ):
            table = DiskOffloadEngramTable(
                num_embeddings=num_embeddings,
                dim=dim,
                block_size=block_size,
                packed_fp4=packed_fp4,
                head_start=h_start,
                part_n_hash_cols=12,
                n_hash_cols=24,
                vocab_start_idx=v_start,
                vocab_end_idx=v_end,
            )
            table.bind_from_tensor("weight", yielded["layers.1.engram.embed.weight"])
            table.bind_from_tensor("scale", yielded["layers.1.engram.embed.scale"])
            assert table.is_bound

            # Build test IDs with duplicates, boundaries, DEAD_ID (-1), and other rank's IDs
            num_tokens = 16
            local_ids = torch.randint(v_start, v_end, (num_tokens, 12), dtype=torch.int32, generator=rng)
            # Force duplicates and edge IDs
            local_ids[0, 0] = v_start
            local_ids[0, 1] = v_end - 1
            local_ids[1, 0] = v_start  # duplicate
            local_ids[2, :] = -1  # DEAD_ID (image span)
            local_ids[3, 5] = (v_end if tp_rank == 0 else v_start - 1)  # unowned

            unique_np, row_map = table.prepare_unique_plan(local_ids)
            # Verify sorted & unique & within [v_start, v_end)
            assert np.all(unique_np[:-1] < unique_np[1:])
            assert int(unique_np[0]) >= v_start and int(unique_np[-1]) < v_end

            # Test both single-thread and multi-thread preadv
            for use_pool in (False, True):
                w_buf = torch.empty((len(unique_np), row_bytes), dtype=torch.uint8)
                s_buf = torch.empty((len(unique_np), scale_dim), dtype=torch.uint8)
                table.advise_rows(unique_np)
                if use_pool:
                    with ThreadPoolExecutor(max_workers=4) as ex:
                        table.read_unique_rows(unique_np, w_buf, s_buf, executor=ex)
                else:
                    table.read_unique_rows(unique_np, w_buf, s_buf, executor=None)

                # Byte-for-byte parity with ground truth
                uid_t = torch.from_numpy(unique_np)
                assert torch.equal(w_buf, raw_w_u8[uid_t])
                assert torch.equal(s_buf, raw_s_u8[uid_t])

                # Decode parity check against direct reference
                decoded = decode_engram_rows_cpu(
                    w_buf, s_buf, row_map, dim=dim, block_size=block_size, packed_fp4=packed_fp4
                ).view(num_tokens, 12, dim)
                # Dead token row 2 and unowned slot (3, 5) must be exact 0.0
                assert (decoded[2] == 0).all()
                assert (decoded[3, 5] == 0).all()
                # Owned duplicate rows must match each other and ground truth
                assert torch.equal(decoded[0, 0], decoded[1, 0])
                ref_row0 = decode_engram_rows_cpu(
                    raw_w_u8[v_start : v_start + 1],
                    raw_s_u8[v_start : v_start + 1],
                    torch.tensor([0], dtype=torch.int32),
                    dim=dim,
                    block_size=block_size,
                    packed_fp4=packed_fp4,
                )[0]
                assert torch.equal(decoded[0, 0], ref_row0)
                assert torch.isfinite(decoded).all()

            table.close()

    tag = "mxfp4" if packed_fp4 else "fp8"
    print(f"[PASS] test_synthetic_disk_engram ({tag})")


def test_weights_mapper_preserves_disk_sentinel() -> None:
    from vllm.models.deepseek_v41.common.disk_engram import DiskEngramSource
    from vllm.models.deepseek_v41.nvidia.model import _make_deepseek_v4_weights_mapper

    mapper = _make_deepseek_v4_weights_mapper("fp4")
    src_w = DiskEngramSource("/fake/47.safetensors", 664, (100, 256), torch.float8_e4m3fn)
    src_s = DiskEngramSource("/fake/47.safetensors", 26264, (100, 8), torch.float8_e8m0fnu)
    t_w = torch.empty((0, 256), dtype=torch.float8_e4m3fn)
    t_w._disk_engram_source = src_w  # type: ignore[attr-defined]
    t_s = torch.empty((0, 8), dtype=torch.float8_e8m0fnu)
    t_s._disk_engram_source = src_s  # type: ignore[attr-defined]

    mapped = dict(
        mapper.apply(
            [
                ("layers.1.engram.embed.weight", t_w),
                ("layers.1.engram.embed.scale", t_s),
            ]
        )
    )
    assert "model.layers.1.engram.embed_tokens.weight" in mapped
    assert "model.layers.1.engram.embed_tokens.weight_scale_inv" in mapped
    assert getattr(mapped["model.layers.1.engram.embed_tokens.weight"], "_disk_engram_source") == src_w
    assert getattr(mapped["model.layers.1.engram.embed_tokens.weight_scale_inv"], "_disk_engram_source") == src_s
    print("[PASS] test_weights_mapper_preserves_disk_sentinel")


def test_sm80_mxfp8_modes() -> None:
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
    from vllm.models.deepseek_v41.nvidia.quantization import (
        bf16_mxfp8_linear_method_cls,
        mxfp8_linear_as_bf16,
        mxfp8_linear_method_cls,
        sm80_mxfp8_mode,
    )

    class DummyLinear:
        pass

    class DeepseekV4GroupedWoA:
        pass

    wo_a_layer = DeepseekV4GroupedWoA()
    other_layer = DummyLinear()

    with patch("vllm.platforms.current_platform.is_device_capability", side_effect=lambda cc: cc == 80):
        with patch.dict(os.environ, {"VLLM_DSV41_SM80_MXFP8_MODE": "stock"}):
            assert sm80_mxfp8_mode() == "stock"
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.attn.wq_b") is True
            assert mxfp8_linear_method_cls(other_layer, "layers.0.attn.wq_b") is bf16_mxfp8_linear_method_cls()

        with patch.dict(os.environ, {"VLLM_DSV41_SM80_MXFP8_MODE": "bf16"}):
            assert sm80_mxfp8_mode() == "bf16"
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.attn.wq_b") is True
            assert mxfp8_linear_as_bf16(wo_a_layer, "layers.0.attn.wo_a") is True

        with patch.dict(os.environ, {"VLLM_DSV41_SM80_MXFP8_MODE": "marlin"}):
            assert sm80_mxfp8_mode() == "marlin"
            assert mxfp8_linear_as_bf16(wo_a_layer, "layers.0.attn.wo_a") is True
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.attn.wo_a") is True
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.attn.wq_b") is False
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.attn.wo_b") is False
            assert mxfp8_linear_as_bf16(other_layer, "layers.0.ffn.shared_experts.gate_up_proj") is False
            assert mxfp8_linear_as_bf16(other_layer, "layers.1.engram.wkv") is False
            assert mxfp8_linear_method_cls(wo_a_layer, "layers.0.attn.wo_a") is bf16_mxfp8_linear_method_cls()
            assert mxfp8_linear_method_cls(other_layer, "layers.0.attn.wq_b") is ModelOptLinearMethod

        with patch.dict(os.environ, {"VLLM_DSV41_SM80_MXFP8_MODE": "invalid_xyz"}):
            try:
                sm80_mxfp8_mode()
                raise AssertionError("invalid mode should raise ValueError")
            except ValueError:
                pass

    print("[PASS] test_sm80_mxfp8_modes")


def test_per_layer_variable_k() -> None:
    from vllm.models.deepseek_v41.nvidia.model import (
        resolve_layer_n_routed_experts,
        resolve_max_n_routed_experts,
    )

    # Uniform K
    cfg_uniform = SimpleNamespace(
        num_hidden_layers=40,
        n_routed_experts=192,
        dspark_n_routed_experts=128,
    )
    assert resolve_layer_n_routed_experts(cfg_uniform, 0) == 192
    assert resolve_layer_n_routed_experts(cfg_uniform, 39) == 192
    assert resolve_layer_n_routed_experts(cfg_uniform, 40) == 128
    assert resolve_max_n_routed_experts(cfg_uniform) == 192

    # Variable per-layer K
    per_layer = [192] * 10 + [208] * 16 + [176] * 10 + [144] * 4
    cfg_var = SimpleNamespace(
        num_hidden_layers=40,
        n_routed_experts=192,
        n_routed_experts_per_layer=per_layer,
        dspark_n_routed_experts=128,
    )
    assert resolve_layer_n_routed_experts(cfg_var, 0) == 192
    assert resolve_layer_n_routed_experts(cfg_var, 15) == 208
    assert resolve_layer_n_routed_experts(cfg_var, 30) == 176
    assert resolve_layer_n_routed_experts(cfg_var, 39) == 144
    assert resolve_layer_n_routed_experts(cfg_var, 40) == 128
    assert resolve_layer_n_routed_experts(cfg_var, 42) == 128
    assert resolve_max_n_routed_experts(cfg_var) == 208

    # Bad length must raise
    cfg_bad = SimpleNamespace(
        num_hidden_layers=40,
        n_routed_experts=192,
        n_routed_experts_per_layer=[192] * 39,
    )
    try:
        resolve_layer_n_routed_experts(cfg_bad, 0)
        raise AssertionError("mismatched length must raise")
    except ValueError:
        pass

    print("[PASS] test_per_layer_variable_k")


def test_pcie_p2p_gates() -> None:
    from vllm.models.deepseek_v41.nvidia.ops.mhc import supports_ampere_all_reduce
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (
        supports_column_gathers,
    )

    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            enable_expert_parallel=False,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=5120),
        ),
    )
    fake_tp_group = SimpleNamespace(
        device_communicator=SimpleNamespace(
            ca_comm=SimpleNamespace(disabled=False, fully_connected=False)
        )
    )

    with (
        patch("vllm.platforms.current_platform.is_device_capability", side_effect=lambda cc: cc == 80),
        patch("vllm.models.deepseek_v41.nvidia.ops.mhc.get_tp_group", return_value=fake_tp_group),
        patch("vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns.get_tp_group", return_value=fake_tp_group),
    ):
        with patch.dict(os.environ, {"VLLM_DSV41_ALLOW_PCIE_P2P": "0"}):
            assert supports_ampere_all_reduce(fake_cfg) is False
            assert supports_column_gathers(fake_cfg) is False
        with patch.dict(os.environ, {"VLLM_DSV41_ALLOW_PCIE_P2P": "1"}):
            assert supports_ampere_all_reduce(fake_cfg) is True
            assert supports_column_gathers(fake_cfg) is True

    print("[PASS] test_pcie_p2p_gates")


def test_fitq_hybrid_dispatch_and_dspark_patch() -> None:
    import inspect

    from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
    from vllm.models.deepseek_v41.nvidia.fitq_moe import (
        FitqHybrid2BucketMoEMethod,
        FitqTP2MoEMethod,
        maybe_fitq_hybrid_moe_method,
    )

    # Verify Patch #13 (no throwaway embed_tokens / lm_head allocation in dspark.py)
    m_src = inspect.getsource(dspark_mod.DSparkDeepseekV4Model.__init__)
    c_src = inspect.getsource(dspark_mod.DSparkDeepseekV4ForCausalLM.__init__)
    assert "self.embed_tokens: VocabParallelEmbedding | None = None" in m_src
    assert "self.lm_head: ParallelLMHead | None = None" in c_src

    # Verify Patch #12 dispatch on pure-FITQ (H=0), 2-bucket (H>0,C>0), pure-FP4 (C=0), and MTP (L>=40)
    n_fp4 = [0, 0, 0, 48] + [0] * 35 + [256]
    n_fitq = [240, 240, 240, 208] + [240] * 35 + [0]
    fake_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/fake/model",
            hf_config=SimpleNamespace(
                text_config=SimpleNamespace(
                    num_hidden_layers=40,
                    fitq_hybrid_experts={
                        "manifest": "fitq_t3/manifest.json",
                        "n_fp4_per_layer": n_fp4,
                        "n_fitq_per_layer": n_fitq,
                    },
                )
            ),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        load_config=SimpleNamespace(load_format="auto"),
    )
    fake_moe = SimpleNamespace(num_experts=256, num_local_experts=256)

    with (
        patch(
            "vllm.models.deepseek_v41.nvidia.fitq_moe.get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        patch.object(FitqTP2MoEMethod, "__init__", return_value=None) as p_t3,
        patch.object(FitqHybrid2BucketMoEMethod, "__init__", return_value=None) as p_2b,
    ):
        # Pure FITQ layer (L00)
        m0 = maybe_fitq_hybrid_moe_method(fake_moe, "model.layers.0.ffn.experts")
        assert isinstance(m0, FitqTP2MoEMethod)
        assert p_t3.call_count == 1
        # 2-bucket hybrid layer (L03)
        m3 = maybe_fitq_hybrid_moe_method(fake_moe, "model.layers.3.ffn.experts")
        assert isinstance(m3, FitqHybrid2BucketMoEMethod)
        assert p_2b.call_count == 1
        # Pure MXFP4 layer (L39) -> None (falls back to stock MarlinMxfp4MoEMethod)
        assert maybe_fitq_hybrid_moe_method(fake_moe, "model.layers.39.ffn.experts") is None
        # MTP/DSpark layer (L40) -> None (always native MXFP4)
        assert maybe_fitq_hybrid_moe_method(fake_moe, "model.layers.40.ffn.experts") is None
        # Non-expert prefix -> None
        assert maybe_fitq_hybrid_moe_method(fake_moe, "model.layers.0.attn.wq_b") is None

    print("[PASS] test_fitq_hybrid_dispatch_and_dspark_patch")


def test_real_checkpoint_zero_mmap_and_io_probe() -> None:
    """Validate zero-mmap header binding & real NVMe preadv on actual 95 GiB Engram shards."""
    from vllm.models.deepseek_v41.common.disk_engram import (
        DiskOffloadEngramTable,
        decode_engram_rows_cpu,
        has_disk_engram_tensors,
        iter_disk_engram_shard,
    )

    ckpt = os.environ.get("DSV41_TEST_CKPT", "")
    s47 = os.path.join(ckpt, "model-00047-of-00048.safetensors")
    s48 = os.path.join(ckpt, "model-00048-of-00048.safetensors")
    if not (os.path.isfile(s47) and os.path.isfile(s48)):
        print("[SKIP] test_real_checkpoint_zero_mmap_and_io_probe (checkpoint not found)")
        return

    assert has_disk_engram_tensors(s47)
    assert has_disk_engram_tensors(s48)

    # Only iterate engram embed keys (skip reading 157MB wkv in this quick probe, then verify 1 small tensor)
    t0 = time.perf_counter()
    loaded_47 = dict(
        iter_disk_engram_shard(
            s47, should_skip=lambda n: n.endswith("wkv.weight")
        )
    )
    loaded_48 = dict(
        iter_disk_engram_shard(
            s48, should_skip=lambda n: n.endswith("wkv.weight")
        )
    )
    bind_ms = (time.perf_counter() - t0) * 1000.0
    assert loaded_47["layers.1.engram.q_weight"].shape == (4, 5120)
    assert loaded_47["layers.1.engram.embed.weight"].shape == (0, 256)
    assert loaded_48["layers.14.engram.embed.weight"].shape == (0, 256)

    t1 = DiskOffloadEngramTable(
        num_embeddings=384006168,
        dim=256,
        block_size=32,
        packed_fp4=False,
        head_start=0,
        part_n_hash_cols=12,
        n_hash_cols=24,
        vocab_start_idx=0,
        vocab_end_idx=192000000,
    )
    t14 = DiskOffloadEngramTable(
        num_embeddings=384016682,
        dim=256,
        block_size=32,
        packed_fp4=False,
        head_start=0,
        part_n_hash_cols=12,
        n_hash_cols=24,
        vocab_start_idx=0,
        vocab_end_idx=192000000,
    )
    t1.bind_from_tensor("weight", loaded_47["layers.1.engram.embed.weight"])
    t1.bind_from_tensor("scale", loaded_47["layers.1.engram.embed.scale"])
    t14.bind_from_tensor("weight", loaded_48["layers.14.engram.embed.weight"])
    t14.bind_from_tensor("scale", loaded_48["layers.14.engram.embed.scale"])

    # Simulate decode / DSpark verify / prefill with fresh random IDs per trial (cold) + 1 warm repeat
    rng = torch.Generator().manual_seed(20261215)
    for label, n_tok in [("decode-1tok(24r)", 1), ("dspark-6tok(144r)", 6), ("prefill-256tok(6144r)", 256)]:
        for workers in (0, 4, 8):
            ids1 = torch.randint(0, 192000000, (n_tok, 12), dtype=torch.int32, generator=rng)
            ids14 = torch.randint(0, 192000000, (n_tok, 12), dtype=torch.int32, generator=rng)
            ex = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
            try:
                times = []
                for rep in range(2):
                    ts = time.perf_counter()
                    u1, m1 = t1.prepare_unique_plan(ids1)
                    u14, m14 = t14.prepare_unique_plan(ids14)
                    t1.advise_rows(u1)
                    t14.advise_rows(u14)
                    w1 = torch.empty((len(u1), 256), dtype=torch.uint8)
                    sc1 = torch.empty((len(u1), 8), dtype=torch.uint8)
                    w14 = torch.empty((len(u14), 256), dtype=torch.uint8)
                    sc14 = torch.empty((len(u14), 8), dtype=torch.uint8)
                    t1.read_unique_rows(u1, w1, sc1, executor=ex)
                    t14.read_unique_rows(u14, w14, sc14, executor=ex)
                    times.append((time.perf_counter() - ts) * 1000.0)
                    if rep == 0 and workers == 0 and n_tok == 6:
                        dec1 = decode_engram_rows_cpu(w1, sc1, m1, dim=256, block_size=32, packed_fp4=False)
                        assert torch.isfinite(dec1).all()
                        assert float(dec1.abs().max()) > 0.0
            finally:
                if ex is not None:
                    ex.shutdown(wait=True)
            print(
                f"  [IO-PROBE] {label:22s} workers={workers} -> "
                f"cold={times[0]:6.2f} ms, warm={times[1]:5.2f} ms (u1={len(u1)}, u14={len(u14)})"
            )

    t1.close()
    t14.close()
    print(f"[PASS] test_real_checkpoint_zero_mmap_and_io_probe (bind={bind_ms:.2f} ms)")


def test_fitq_prepack_bit_exact_parity() -> None:
    """Verify offline prepack_fitq + fast prepacked reader matches legacy
    _pack_fitq_layer_for_tp byte-for-byte on synthetic TP=2 layers."""
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    workstation_dir = Path(__file__).resolve().parent
    if str(workstation_dir) not in sys.path:
        sys.path.insert(0, str(workstation_dir))
    _scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    import prepack_fitq_tp2
    import vllm.models.deepseek_v41.nvidia.fitq_moe as fm

    D = 64
    I_full = 64
    tp_size = 2
    I_loc = I_full // tp_size
    gu_w = fm._FITQ_CODE_W["t3"][0]
    dn_w = fm._FITQ_CODE_W["t3"][0]

    rng = np.random.default_rng(20261220)
    fake_ops = SimpleNamespace(fitq_code_id=lambda c: {"t3": 7}[c])

    with tempfile.TemporaryDirectory() as td:
        fitq_dir = Path(td) / "fitq_t3"
        fitq_dir.mkdir()

        signs_chunks: list[bytes] = []
        signs_tensors: dict[str, Any] = {}
        s_off = 0

        def add_sign(name: str, n_elems: int, block: int) -> None:
            nonlocal s_off
            arr = rng.integers(0, 2**31 - 1, size=(n_elems // 32,), dtype=np.uint32)
            b = arr.tobytes()
            signs_chunks.append(b)
            signs_tensors[name] = {"block": block, "parts": {"bits": [s_off, len(b)]}}
            s_off += len(b)

        layers_meta: dict[str, Any] = {}
        for l_idx, (n_fp4, n_fitq) in [(0, (2, 3)), (1, (0, 2))]:
            shared_name = f"L{l_idx}.in.ffn.experts.gate_up"
            add_sign(shared_name, D, 32)
            l_chunks: list[bytes] = []
            l_off = 0

            def add_l(arr: np.ndarray) -> list[int]:
                nonlocal l_off
                b = np.ascontiguousarray(arr).tobytes()
                l_chunks.append(b)
                rec = [l_off, len(b)]
                l_off += len(b)
                return rec

            experts = []
            for e_idx in range(n_fitq):
                dn_sign_name = f"L{l_idx}.in.ffn.experts.{e_idx}.down"
                add_sign(dn_sign_name, I_full, 32)
                gu_st = rng.integers(0, 2**32 - 1, size=((2 * I_full) // 16, D // 16, gu_w), dtype=np.uint32)
                gu_sr = rng.standard_normal(size=(2 * I_full,)).astype(np.float16)
                gu_os = rng.integers(0, 2**32 - 1, size=((2 * I_full) // 32,), dtype=np.uint32)
                dn_st = rng.integers(0, 2**32 - 1, size=(D // 16, I_full // 16, dn_w), dtype=np.uint32)
                dn_sr = rng.standard_normal(size=(D,)).astype(np.float16)
                dn_os = rng.integers(0, 2**32 - 1, size=(D // 32,), dtype=np.uint32)
                experts.append({
                    "local_cold_idx": e_idx,
                    "gate_up": {
                        "code": "t3",
                        "rot_in": 32,
                        "rot_out": 32,
                        "unit": 0.0209,
                        "parts": {
                            "out_signs": add_l(gu_os),
                            "s_row": add_l(gu_sr),
                            "streams": add_l(gu_st),
                        },
                    },
                    "down": {
                        "code": "t3",
                        "rot_in": 32,
                        "rot_out": 32,
                        "sign_in": dn_sign_name,
                        "unit": 0.0195,
                        "parts": {
                            "out_signs": add_l(dn_os),
                            "s_row": add_l(dn_sr),
                            "streams": add_l(dn_st),
                        },
                    },
                })
            l_file = f"layer_{l_idx:02d}.bin"
            (fitq_dir / l_file).write_bytes(b"".join(l_chunks))
            layers_meta[str(l_idx)] = {
                "n_fp4": n_fp4,
                "n_fitq": n_fitq,
                "file": l_file,
                "shared_gu_sign_in": shared_name,
                "experts": experts,
            }

        (fitq_dir / "signs.bin").write_bytes(b"".join(signs_chunks))
        manifest_path = fitq_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "signs_file": "signs.bin",
                "signs_tensors": signs_tensors,
                "total_fitq_experts": 5,
                "total_fitq_bytes": 0,
                "layers": layers_meta,
            }),
            encoding="utf-8",
        )

        # Build prepacked TP=2 artifacts
        prepack_fitq_tp2.prepack_fitq(
            manifest_path=manifest_path,
            hidden_size=D,
            intermediate_size=I_full,
            tp_size=tp_size,
            compute_sha256=True,
        )

        # Compare legacy vs prepacked on CPU for both ranks and both layers
        with patch.object(fm, "_load_fitq_ops", return_value=fake_ops):
            for tp_rank in range(tp_size):
                for l_idx in (0, 1):
                    with patch.dict(os.environ, {"VLLM_DSV41_FITQ_PREPACK": "0"}):
                        leg = fm._pack_fitq_layer_for_tp(
                            manifest_path=manifest_path,
                            layer_idx=l_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            hidden_size=D,
                            intermediate_size_per_partition=I_loc,
                            device=torch.device("cpu"),
                        )
                    with patch.dict(os.environ, {"VLLM_DSV41_FITQ_PREPACK": "1"}):
                        fast = fm._pack_fitq_layer_for_tp(
                            manifest_path=manifest_path,
                            layer_idx=l_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            hidden_size=D,
                            intermediate_size_per_partition=I_loc,
                            device=torch.device("cpu"),
                        )
                    assert torch.equal(leg["pool"], fast["pool"])
                    assert torch.equal(leg["shared_gu_sign"], fast["shared_gu_sign"])
                    assert torch.equal(leg["meta"], fast["meta"])
                    assert torch.equal(leg["units"], fast["units"])
                    assert torch.equal(leg["expert_map"], fast["expert_map"])
                    assert leg["shared_gu_rot_in"] == fast["shared_gu_rot_in"]
                    assert leg["gu_code_id"] == fast["gu_code_id"]
                    assert leg["dn_code_id"] == fast["dn_code_id"]
                    # Relative offsets embedded in ptrs must match identically
                    leg_rel = leg["ptrs"].clone()
                    fast_rel = fast["ptrs"].clone()
                    leg_base = int(leg["pool"].data_ptr())
                    fast_base = int(fast["pool"].data_ptr())
                    leg_si = int(leg["shared_gu_sign"].data_ptr())
                    fast_si = int(fast["shared_gu_sign"].data_ptr())
                    leg_rel = torch.where(leg_rel == leg_si, torch.tensor(-2), leg_rel - leg_base)
                    fast_rel = torch.where(fast_rel == fast_si, torch.tensor(-2), fast_rel - fast_base)
                    assert torch.equal(leg_rel, fast_rel)

            # All readers must auto-close once final layer finishes
            assert not fm._PREPACK_READERS

            # Verify in-place reload (Sleep Mode level 2) preserves data_ptr and bytes
            for tp_rank in range(tp_size):
                pools = {}
                for l_idx in (0, 1):
                    with patch.dict(os.environ, {"VLLM_DSV41_FITQ_PREPACK": "1"}):
                        orig = fm._pack_fitq_layer_for_tp(
                            manifest_path=manifest_path,
                            layer_idx=l_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            hidden_size=D,
                            intermediate_size_per_partition=I_loc,
                            device=torch.device("cpu"),
                        )
                    ref = orig["pool"].clone()
                    orig["pool"].zero_()
                    pools[l_idx] = (orig["pool"], int(orig["pool"].data_ptr()), ref)
                for l_idx in (0, 1):
                    buf, old_ptr, ref = pools[l_idx]
                    with patch.dict(os.environ, {"VLLM_DSV41_FITQ_PREPACK": "1"}):
                        fm._reload_fitq_layer_inplace(
                            manifest_path=manifest_path,
                            layer_idx=l_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            hidden_size=D,
                            intermediate_size_per_partition=I_loc,
                            pool_gpu=buf,
                        )
                    assert int(buf.data_ptr()) == old_ptr
                    assert torch.equal(buf, ref)
            assert not fm._PREPACK_READERS

    print("[PASS] test_fitq_prepack_bit_exact_parity")


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", (
        "Run with CUDA_VISIBLE_DEVICES='' so GPUs are never touched!"
    )
    test_engram_config_validation()
    _run_synthetic_disk_engram_test(packed_fp4=False)
    _run_synthetic_disk_engram_test(packed_fp4=True)
    test_weights_mapper_preserves_disk_sentinel()
    test_sm80_mxfp8_modes()
    test_per_layer_variable_k()
    test_pcie_p2p_gates()
    test_fitq_hybrid_dispatch_and_dspark_patch()
    test_fitq_prepack_bit_exact_parity()
    test_real_checkpoint_zero_mmap_and_io_probe()
    print("ALL CPU PATCH TESTS PASSED.")


if __name__ == "__main__":
    main()

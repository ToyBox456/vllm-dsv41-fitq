#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent patcher for vLLM 0.35.0 DeepSeek-V4.1-Flash SM80 (2x 80 GiB Ampere / CMP 170HX).

Always restores from `<file>.orig` (created once on first run) before applying
exact anchored edits, so re-running after updating this script produces a clean,
reproducible tree with zero drift.

Patches applied:
  1. `models/deepseek_v41/common/disk_engram.py`: installed from `dsv41_disk_engram.py`.
  2. `config/engram.py`: enable `disk_offload` for `DeepseekV41ForCausalLM` (`engram_layer_ids`).
  3. `model_executor/model_loader/weight_utils.py`: zero-mmap safetensors loading for
     shards carrying `*.engram.embed.{weight,scale}` when `disk_offload=True`.
  4. `models/deepseek_v41/common/engram.py`: `disk_offload` support in
     `ParallelEngramEmbedding`, `Engram`, and `EngramBatch`.
  5. `models/deepseek_v41/nvidia/model.py`:
     - Engram `disk_offload` hooks (no prefetch stream, no hash/lookup in graph forward,
       post-load fd binding validation).
     - Per-layer variable K (`n_routed_experts_per_layer`) in `DeepseekV4MoE`,
       `DeepseekV4Model.get_expert_mapping`, and `DeepseekV41LLMForCausalLM.set_moe_parameters`.
  6. `models/deepseek_v41/nvidia/model_state.py`: initialize `DiskEngramStager` and stage
     disk-offloaded Engram rows in `prepare_inputs()` (outside CUDA graphs).
  7. `models/deepseek_v41/quant_config.py` + `models/deepseek_v41/nvidia/quantization.py`:
     `VLLM_DSV41_SM80_MXFP8_MODE=stock|bf16|marlin` VRAM diet (`bf16` disables
     `pack_for_gemv()`; `marlin` keeps BF16 only on `wo_a` and uses Marlin MXFP8
     for all other dense linears).
  8. `models/deepseek_v41/nvidia/ops/mhc.py` + `specialized_decode/ampere/columns.py`:
     `VLLM_DSV41_ALLOW_PCIE_P2P=1` permits SM80 Lamport TP=2 all-reduce/all-gather
     over PCIe P2P when `ca_comm` is active.
  9. `models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py` + `all_gather.py`:
     sync `self.ctas` via TP group MIN for asymmetric SM counts (126 vs 108 SMs).
  10. `model_executor/layers/fused_moe/router/dsv4_topk.py`:
      widen Triton top-k guard to `_TOPK <= shape[1] <= 512` for non-uniform REAP `K_l`.
  11. `v1/worker/gpu/sample/penalties.py` + `entrypoints/openai/{chat_completion,completion}/protocol.py`:
      output-only sliding-window `repeat_last_n` (`> 0` penalizes only the last `N`
      generated tokens and skips `prompt_bin_mask`; `0` disables `repetition_penalty`;
      `< 0` or omitted keeps stock vLLM full-context behavior).
  12. `models/deepseek_v41/nvidia/fitq_moe.py` (installed from `dsv41_fitq_moe.py`,
      plus optional `_fitq_C.so` if present in `patch_dir`) + `quant_config.py`:
      dispatch `fitq_hybrid_experts` backbone MoE layers to `FitqTP2MoEMethod`
      (pure FITQ t3) or `FitqHybrid2BucketMoEMethod` (Hot MXFP4 + Cold FITQ t3).
  13. `models/deepseek_v41/nvidia/dspark.py`: skip throwaway duplicate
      `VocabParallelEmbedding` and `ParallelLMHead` allocations during draft
      init (`has_own_embed_tokens = has_own_lm_head = False`, aliased from target
      immediately after load), saving ~1.23 GiB/GPU transient peak VRAM.
  14. `device_allocator/__init__.py`, `v1/worker/gpu_worker.py`,
      `model_executor/layers/quantization/mxfp4.py`, `v1/worker/gpu/model_runner.py`:
      Sleep Mode Level 2 (`"fitq"` deferrable tag, 0 B weight CPU backup, in-place
      `O_DIRECT` FITQ reload on wake), deferred FITQ pool materialization with target
      weights MemPool trim (~6 GiB lower cold-boot peak), and `Mxfp4MoEMethod` reload
      leak guard.
"""

from __future__ import annotations

import ast
import os
import shutil
import sys
from pathlib import Path


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch anchor failed for {label}: expected 1 occurrence, found {count}"
        )
    return src.replace(old, new, 1)


def _patch_file(path: Path, edits: list[tuple[str, str]], tag: str) -> None:
    orig = Path(f"{path}.orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    content = orig.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(edits):
        content = _replace_once(content, old, new, f"{tag}[{idx}] ({path.name})")
    ast.parse(content, filename=str(path))
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    print(f"  patched: {path.name} ({len(edits)} edits)")


def apply_all(vllm_root: Path, patch_dir: Path) -> None:
    # 1. Install helper module
    dst_helper = vllm_root / "models/deepseek_v41/common/disk_engram.py"
    src_helper = patch_dir / "dsv41_disk_engram.py"
    helper_text = src_helper.read_text(encoding="utf-8")
    ast.parse(helper_text, filename=str(dst_helper))
    shutil.copy2(src_helper, dst_helper)
    print(f"  installed: {dst_helper.relative_to(vllm_root)}")

    # 2. config/engram.py
    _patch_file(
        vllm_root / "config/engram.py",
        [
            (
                '        if self.disk_offload:\n'
                '            from vllm.platforms import current_platform\n'
                '\n'
                '            if field != "ple_layer_ids" or not current_platform.is_cuda():\n'
                '                raise ValueError("disk_offload requires a Qwen4Exp model on CUDA")',
                '        if self.disk_offload:\n'
                '            from vllm.platforms import current_platform\n'
                '\n'
                '            if (\n'
                '                field not in ("ple_layer_ids", "engram_layer_ids")\n'
                '                or not current_platform.is_cuda()\n'
                '            ):\n'
                '                raise ValueError(\n'
                '                    "disk_offload requires a Qwen4Exp or DeepSeek-V4.1 model on CUDA"\n'
                '                )\n'
                '            if self.peer_group_size:\n'
                '                raise ValueError(\n'
                '                    "Engram pool is incompatible with disk_offload"\n'
                '                )',
            ),
            (
                '            self.dp_shared_memory = (\n'
                '                self.cpu_offload\n'
                '                and not self.use_thp\n'
                '                and not self.peer_group_size',
                '            self.dp_shared_memory = (\n'
                '                self.cpu_offload\n'
                '                and not self.disk_offload\n'
                '                and not self.use_thp\n'
                '                and not self.peer_group_size',
            ),
            (
                '        if self.disk_offload and parallel_config.enable_elastic_ep:\n'
                '            raise ValueError("disk_offload is not supported with elastic EP.")',
                '        if self.disk_offload and parallel_config.enable_elastic_ep:\n'
                '            raise ValueError("disk_offload is not supported with elastic EP.")\n'
                '        if self.disk_offload and self.embedding_across_dp:\n'
                '            raise ValueError(\n'
                '                "disk_offload is not supported with embedding_across_dp."\n'
                '            )',
            ),
        ],
        tag="config/engram.py",
    )

    # 3. model_executor/model_loader/weight_utils.py
    _patch_file(
        vllm_root / "model_executor/model_loader/weight_utils.py",
        [
            (
                '        else:\n'
                '            with safe_open(st_file, framework="pt") as f:\n'
                '                for name in f.keys():  # noqa: SIM118\n'
                '                    if should_skip_weight(name, local_expert_ids):\n'
                '                        continue\n'
                '                    param = f.get_tensor(name)\n'
                '                    yield name, param',
                '        else:\n'
                '            from vllm.config import get_current_vllm_config_or_none\n'
                '\n'
                '            _vllm_cfg = get_current_vllm_config_or_none()\n'
                '            _engram_cfg = (\n'
                '                _vllm_cfg.engram_config if _vllm_cfg is not None else None\n'
                '            )\n'
                '            _handled_disk_engram = False\n'
                '            if _engram_cfg is not None and _engram_cfg.disk_offload:\n'
                '                from vllm.models.deepseek_v41.common.disk_engram import (\n'
                '                    has_disk_engram_tensors,\n'
                '                    iter_disk_engram_shard,\n'
                '                )\n'
                '\n'
                '                if has_disk_engram_tensors(st_file):\n'
                '                    _handled_disk_engram = True\n'
                '                    yield from iter_disk_engram_shard(\n'
                '                        st_file,\n'
                '                        should_skip=lambda n: should_skip_weight(\n'
                '                            n, local_expert_ids\n'
                '                        ),\n'
                '                    )\n'
                '            if not _handled_disk_engram:\n'
                '                with safe_open(st_file, framework="pt") as f:\n'
                '                    for name in f.keys():  # noqa: SIM118\n'
                '                        if should_skip_weight(name, local_expert_ids):\n'
                '                            continue\n'
                '                        param = f.get_tensor(name)\n'
                '                        yield name, param',
            ),
        ],
        tag="weight_utils.py",
    )

    # 4. models/deepseek_v41/common/engram.py
    _patch_file(
        vllm_root / "models/deepseek_v41/common/engram.py",
        [
            (
                '    _shared_memory: DPSharedEngramStorage | None = None\n'
                '    _packed: torch.Tensor | None = None\n'
                '    packed_fp4: bool = False\n'
                '\n'
                '    def __init__(\n'
                '        self,\n'
                '        num_embeddings: int,\n'
                '        dim: int,\n'
                '        head_sizes: tuple[int, ...],\n'
                '        block_size: int = 32,\n'
                '        cpu_offload: bool = False,\n'
                '        dp_shared_memory: bool = False,\n'
                '        use_thp: bool = False,\n'
                '        packed_fp4: bool = False,\n'
                '    ) -> None:\n'
                '        super().__init__()\n'
                '        assert head_sizes and all(size > 0 for size in head_sizes)\n'
                '        assert sum(head_sizes) <= num_embeddings\n'
                '        assert not packed_fp4 or dim % 2 == 0\n'
                '        self.packed_fp4 = packed_fp4\n'
                '        self.row_bytes = dim // 2 if packed_fp4 else dim\n'
                '        self.cpu_offload = cpu_offload\n'
                '        self.dp_shared_memory = dp_shared_memory\n'
                '        self.use_thp = use_thp',
                '    _shared_memory: DPSharedEngramStorage | None = None\n'
                '    _packed: torch.Tensor | None = None\n'
                '    _disk_table: object | None = None\n'
                '    packed_fp4: bool = False\n'
                '    disk_offload: bool = False\n'
                '\n'
                '    def __init__(\n'
                '        self,\n'
                '        num_embeddings: int,\n'
                '        dim: int,\n'
                '        head_sizes: tuple[int, ...],\n'
                '        block_size: int = 32,\n'
                '        cpu_offload: bool = False,\n'
                '        dp_shared_memory: bool = False,\n'
                '        use_thp: bool = False,\n'
                '        packed_fp4: bool = False,\n'
                '        disk_offload: bool = False,\n'
                '    ) -> None:\n'
                '        super().__init__()\n'
                '        assert head_sizes and all(size > 0 for size in head_sizes)\n'
                '        assert sum(head_sizes) <= num_embeddings\n'
                '        assert not packed_fp4 or dim % 2 == 0\n'
                '        self.packed_fp4 = packed_fp4\n'
                '        self.row_bytes = dim // 2 if packed_fp4 else dim\n'
                '        # disk_offload takes precedence over cpu_offload.\n'
                '        self.disk_offload = disk_offload\n'
                '        self.cpu_offload = False if disk_offload else cpu_offload\n'
                '        self.dp_shared_memory = False if disk_offload else dp_shared_memory\n'
                '        self.use_thp = False if disk_offload else use_thp\n'
                '        cpu_offload = self.cpu_offload\n'
                '        dp_shared_memory = self.dp_shared_memory\n'
                '        use_thp = self.use_thp',
            ),
            (
                '        self._skip_layerwise_reload = self.cpu_offload and self.peer_rows == 0\n'
                '        self._num_sms = torch.cuda.get_device_properties(\n'
                '            torch.accelerator.current_device_index()\n'
                '        ).multi_processor_count\n'
                '        weight, scales = self._allocate_weights()\n'
                '        self.weight = nn.Parameter(weight, requires_grad=False)\n'
                '        self.weight_scale_inv = nn.Parameter(scales, requires_grad=False)\n'
                '        for param in (self.weight, self.weight_scale_inv):\n'
                '            set_weight_attrs(\n'
                '                param,\n'
                '                {\n'
                '                    "weight_loader": self._weight_loader,\n'
                '                    "engram_vocab_start": row_start,\n'
                '                },\n'
                '            )',
                '        if self.disk_offload:\n'
                '            if self.dp_size > 1:\n'
                '                raise NotImplementedError(\n'
                '                    "DeepSeek-V4.1 Engram disk_offload requires Engram DP size == 1"\n'
                '                )\n'
                '            from .disk_engram import DiskOffloadEngramTable\n'
                '\n'
                '            self._disk_table = DiskOffloadEngramTable(\n'
                '                num_embeddings=self.num_embeddings,\n'
                '                dim=self.dim,\n'
                '                block_size=self.block_size,\n'
                '                packed_fp4=self.packed_fp4,\n'
                '                head_start=self.head_start,\n'
                '                part_n_hash_cols=self.part_n_hash_cols,\n'
                '                n_hash_cols=self.n_hash_cols,\n'
                '                vocab_start_idx=self.vocab_start_idx,\n'
                '                vocab_end_idx=self.vocab_end_idx,\n'
                '            )\n'
                '        self._skip_layerwise_reload = (\n'
                '            (self.cpu_offload or self.disk_offload) and self.peer_rows == 0\n'
                '        )\n'
                '        self._num_sms = (\n'
                '            torch.cuda.get_device_properties(\n'
                '                torch.accelerator.current_device_index()\n'
                '            ).multi_processor_count\n'
                '            if torch.cuda.is_available()\n'
                '            else 1\n'
                '        )\n'
                '        weight, scales = self._allocate_weights()\n'
                '        self.weight = nn.Parameter(weight, requires_grad=False)\n'
                '        self.weight_scale_inv = nn.Parameter(scales, requires_grad=False)\n'
                '        if self.disk_offload:\n'
                '            assert self._disk_table is not None\n'
                '            disk_table = self._disk_table\n'
                '            set_weight_attrs(\n'
                '                self.weight,\n'
                '                {\n'
                '                    "weight_loader": lambda p, lw: disk_table.bind_from_tensor(\n'
                '                        "weight", lw\n'
                '                    ),\n'
                '                    "engram_vocab_start": row_start,\n'
                '                },\n'
                '            )\n'
                '            set_weight_attrs(\n'
                '                self.weight_scale_inv,\n'
                '                {\n'
                '                    "weight_loader": lambda p, lw: disk_table.bind_from_tensor(\n'
                '                        "scale", lw\n'
                '                    ),\n'
                '                    "engram_vocab_start": row_start,\n'
                '                },\n'
                '            )\n'
                '            logger.info(\n'
                '                "Engram table configured for disk_offload (%s): %d local rows "\n'
                '                "(heads %d..%d, 0 B host table allocated)",\n'
                '                "mxfp4" if self.packed_fp4 else "fp8",\n'
                '                self.part_num_embeddings,\n'
                '                self.head_start,\n'
                '                self.head_start + self.part_n_hash_cols - 1,\n'
                '            )\n'
                '        else:\n'
                '            for param in (self.weight, self.weight_scale_inv):\n'
                '                set_weight_attrs(\n'
                '                    param,\n'
                '                    {\n'
                '                        "weight_loader": self._weight_loader,\n'
                '                        "engram_vocab_start": row_start,\n'
                '                    },\n'
                '                )',
            ),
            (
                '    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:\n'
                '        scale_dim = self.dim // self.block_size\n'
                '        weight_dtype = torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn\n'
                '        if torch.get_default_device().type == "meta" or not (',
                '    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:\n'
                '        scale_dim = self.dim // self.block_size\n'
                '        weight_dtype = torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn\n'
                '        if self.disk_offload:\n'
                '            return (\n'
                '                torch.empty(0, self.row_bytes, dtype=weight_dtype),\n'
                '                torch.empty(0, scale_dim, dtype=torch.uint8),\n'
                '            )\n'
                '        if torch.get_default_device().type == "meta" or not (',
            ),
            (
                '        if (\n'
                '            table.dp_size == 1\n'
                '            or any(layer.embed_tokens.packed_fp4 for layer in layers)',
                '        if (\n'
                '            table.dp_size == 1\n'
                '            or any(layer.embed_tokens.disk_offload for layer in layers)\n'
                '            or any(layer.embed_tokens.packed_fp4 for layer in layers)',
            ),
            (
                '        return ParallelEngramEmbedding(\n'
                '            layout.num_embeddings[layer_hash_index],\n'
                '            layout.head_dim,\n'
                '            tuple(size for order in layout.primes[layer_hash_index] for size in order),\n'
                '            cpu_offload=engram_config.cpu_offload,\n'
                '            dp_shared_memory=bool(engram_config.dp_shared_memory),\n'
                '            use_thp=engram_config.use_thp,\n'
                '            packed_fp4=layout.packed_fp4,\n'
                '        )',
                '        return ParallelEngramEmbedding(\n'
                '            layout.num_embeddings[layer_hash_index],\n'
                '            layout.head_dim,\n'
                '            tuple(size for order in layout.primes[layer_hash_index] for size in order),\n'
                '            cpu_offload=engram_config.cpu_offload,\n'
                '            dp_shared_memory=bool(engram_config.dp_shared_memory),\n'
                '            use_thp=engram_config.use_thp,\n'
                '            packed_fp4=layout.packed_fp4,\n'
                '            disk_offload=engram_config.disk_offload,\n'
                '        )',
            ),
            (
                '    def _init_staging(self, max_tokens: int, head_dim: int) -> None:\n'
                '        # Persistent storage keeps lookup addresses stable across graph replays.\n'
                '        self.staged_rows = torch.empty(\n'
                '            max_tokens * self.embed_tokens.dp_size,\n'
                '            self.embed_tokens.part_n_hash_cols,\n'
                '            head_dim,\n'
                '            dtype=torch.bfloat16,\n'
                '        )',
                '    def _init_staging(self, max_tokens: int, head_dim: int) -> None:\n'
                '        # Persistent storage keeps lookup addresses stable across graph replays.\n'
                '        alloc = torch.zeros if self.embed_tokens.disk_offload else torch.empty\n'
                '        self.staged_rows = alloc(\n'
                '            max_tokens * self.embed_tokens.dp_size,\n'
                '            self.embed_tokens.part_n_hash_cols,\n'
                '            head_dim,\n'
                '            dtype=torch.bfloat16,\n'
                '        )',
            ),
            (
                '    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:\n'
                '        """Look up, or prefetch from host memory, rows before the decoder layers\n'
                '        consume them; DP-sharded tables take the group\'s gathered hash IDs."""\n'
                '        rows = self.staged_rows[: hash_ids.shape[0]]',
                '    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:\n'
                '        """Look up, or prefetch from host memory, rows before the decoder layers\n'
                '        consume them; DP-sharded tables take the group\'s gathered hash IDs."""\n'
                '        if self.embed_tokens.disk_offload:\n'
                '            return\n'
                '        rows = self.staged_rows[: hash_ids.shape[0]]',
            ),
        ],
        tag="common/engram.py",
    )

    # 5. models/deepseek_v41/nvidia/model.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/model.py",
        [
            (
                'class DeepseekV4MoE(DeepseekV4MoEBase):\n'
                '    def __init__(\n'
                '        self,\n'
                '        vllm_config: VllmConfig,\n'
                '        prefix: str = "",\n'
                '        use_sequence_parallel: bool = False,\n'
                '        reduce_results: bool = True,\n'
                '    ):\n'
                '        config = vllm_config.model_config.hf_config\n'
                '        n_routed_experts = config.n_routed_experts\n'
                '        n_activated_experts = config.num_experts_per_tok\n'
                '        if extract_layer_index(prefix) >= config.num_hidden_layers:\n'
                '            n_routed_experts = (\n'
                '                getattr(config, "dspark_n_routed_experts", 0) or n_routed_experts\n'
                '            )\n'
                '            n_activated_experts = (\n'
                '                getattr(config, "dspark_num_experts_per_tok", 0) or n_activated_experts\n'
                '            )',
                'def resolve_layer_n_routed_experts(config, layer_idx: int) -> int:\n'
                '    """Resolve routed expert count for layer `layer_idx`.\n'
                '\n'
                '    Supports optional `n_routed_experts_per_layer` list for heterogeneous\n'
                '    REAP checkpoints while keeping single-int `n_routed_experts` and\n'
                '    DSpark (`layer_idx >= num_hidden_layers`) behavior unchanged.\n'
                '    """\n'
                '    if layer_idx >= config.num_hidden_layers:\n'
                '        return int(\n'
                '            getattr(config, "dspark_n_routed_experts", 0)\n'
                '            or config.n_routed_experts\n'
                '        )\n'
                '    per_layer = getattr(config, "n_routed_experts_per_layer", None)\n'
                '    if per_layer is not None:\n'
                '        if len(per_layer) != config.num_hidden_layers:\n'
                '            raise ValueError(\n'
                '                f"n_routed_experts_per_layer length {len(per_layer)} != "\n'
                '                f"num_hidden_layers {config.num_hidden_layers}"\n'
                '            )\n'
                '        k = int(per_layer[layer_idx])\n'
                '        if k <= 0:\n'
                '            raise ValueError(\n'
                '                f"n_routed_experts_per_layer[{layer_idx}] must be > 0, got {k}"\n'
                '            )\n'
                '        return k\n'
                '    return int(config.n_routed_experts)\n'
                '\n'
                '\n'
                'def resolve_max_n_routed_experts(config) -> int:\n'
                '    """Upper bound on backbone routed experts for checkpoint weight mapping."""\n'
                '    per_layer = getattr(config, "n_routed_experts_per_layer", None)\n'
                '    if per_layer is not None:\n'
                '        if len(per_layer) != config.num_hidden_layers:\n'
                '            raise ValueError(\n'
                '                f"n_routed_experts_per_layer length {len(per_layer)} != "\n'
                '                f"num_hidden_layers {config.num_hidden_layers}"\n'
                '            )\n'
                '        vals = [int(k) for k in per_layer]\n'
                '        if any(k <= 0 for k in vals):\n'
                '            raise ValueError("n_routed_experts_per_layer values must be > 0")\n'
                '        return max(vals)\n'
                '    return int(config.n_routed_experts)\n'
                '\n'
                '\n'
                'class DeepseekV4MoE(DeepseekV4MoEBase):\n'
                '    def __init__(\n'
                '        self,\n'
                '        vllm_config: VllmConfig,\n'
                '        prefix: str = "",\n'
                '        use_sequence_parallel: bool = False,\n'
                '        reduce_results: bool = True,\n'
                '    ):\n'
                '        config = vllm_config.model_config.hf_config\n'
                '        layer_idx = extract_layer_index(prefix)\n'
                '        n_routed_experts = resolve_layer_n_routed_experts(config, layer_idx)\n'
                '        n_activated_experts = config.num_experts_per_tok\n'
                '        if layer_idx >= config.num_hidden_layers:\n'
                '            n_activated_experts = (\n'
                '                getattr(config, "dspark_num_experts_per_tok", 0) or n_activated_experts\n'
                '            )',
            ),
            (
                '        engram_prefetch_stream = (\n'
                '            torch.cuda.Stream()\n'
                '            if self.engram_layout is not None\n'
                '            and engram_config is not None\n'
                '            and engram_config.cpu_offload\n'
                '            else None\n'
                '        )\n'
                '        if (\n'
                '            self.engram_layout is not None\n'
                '            and engram_config is not None\n'
                '            and engram_config.dp_shared_memory\n'
                '        ):\n'
                '            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)\n'
                '\n'
                '        if self.engram_layout is not None and engram_config and engram_config.use_thp:',
                '        self.engram_disk_offload = bool(\n'
                '            self.engram_layout is not None\n'
                '            and engram_config is not None\n'
                '            and engram_config.disk_offload\n'
                '        )\n'
                '        engram_prefetch_stream = (\n'
                '            torch.cuda.Stream()\n'
                '            if self.engram_layout is not None\n'
                '            and engram_config is not None\n'
                '            and engram_config.cpu_offload\n'
                '            and not engram_config.disk_offload\n'
                '            else None\n'
                '        )\n'
                '        if (\n'
                '            self.engram_layout is not None\n'
                '            and engram_config is not None\n'
                '            and engram_config.dp_shared_memory\n'
                '            and not engram_config.disk_offload\n'
                '        ):\n'
                '            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)\n'
                '\n'
                '        if (\n'
                '            self.engram_layout is not None\n'
                '            and engram_config\n'
                '            and engram_config.use_thp\n'
                '            and not engram_config.disk_offload\n'
                '        ):',
            ),
            (
                '        if (\n'
                '            self.engram_hash is not None\n'
                '            and input_ids is not None\n'
                '            and is_forward_context_available()\n'
                '        ):\n'
                '            attn_metadata = get_forward_context().attn_metadata',
                '        if (\n'
                '            self.engram_disk_offload\n'
                '            and self.engram_hash is not None\n'
                '            and input_ids is not None\n'
                '            and is_forward_context_available()\n'
                '        ):\n'
                '            # Rows are staged into persistent `engram.staged_rows` in\n'
                '            # `DeepseekV41ModelState.prepare_inputs()` before graph replay.\n'
                '            attn_metadata = get_forward_context().attn_metadata\n'
                '            if isinstance(attn_metadata, list):\n'
                '                attn_metadata = attn_metadata[dbo_current_ubatch_id()]\n'
                '            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():\n'
                '                engram_mask = ~image_sentinel_mask(input_ids)\n'
                '            else:\n'
                '                engram_mask = torch.zeros(\n'
                '                    input_ids.shape[0],\n'
                '                    dtype=torch.bool,\n'
                '                    device=input_ids.device,\n'
                '                )\n'
                '            assert self.engram_layout is not None\n'
                '            engram_hashes = input_ids.new_empty(\n'
                '                (input_ids.shape[0], len(self.engram_layout.layer_ids), 0),\n'
                '                dtype=torch.int32,\n'
                '            )\n'
                '        elif (\n'
                '            self.engram_hash is not None\n'
                '            and input_ids is not None\n'
                '            and is_forward_context_available()\n'
                '        ):\n'
                '            attn_metadata = get_forward_context().attn_metadata',
            ),
            (
                '    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:\n'
                '        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))\n'
                '        if first_layer.ffn.use_native_mega_moe:\n'
                '            return make_deepseek_v4_expert_params_mapping(self.config.n_routed_experts)\n'
                '        # Params for weights, fp8 weight scales, fp8 activation scales\n'
                '        # (param_name, weight_name, expert_id, shard_id)\n'
                '        return fused_moe_make_expert_params_mapping(\n'
                '            self,\n'
                '            ckpt_gate_proj_name="w1",\n'
                '            ckpt_down_proj_name="w2",\n'
                '            ckpt_up_proj_name="w3",\n'
                '            num_experts=self.config.n_routed_experts,\n'
                '            num_redundant_experts=first_layer.ffn.n_redundant_experts,\n'
                '        )',
                '    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:\n'
                '        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))\n'
                '        max_experts = resolve_max_n_routed_experts(self.config)\n'
                '        if first_layer.ffn.use_native_mega_moe:\n'
                '            return make_deepseek_v4_expert_params_mapping(max_experts)\n'
                '        # Params for weights, fp8 weight scales, fp8 activation scales\n'
                '        # (param_name, weight_name, expert_id, shard_id)\n'
                '        return fused_moe_make_expert_params_mapping(\n'
                '            self,\n'
                '            ckpt_gate_proj_name="w1",\n'
                '            ckpt_down_proj_name="w2",\n'
                '            ckpt_up_proj_name="w3",\n'
                '            num_experts=max_experts,\n'
                '            num_redundant_experts=first_layer.ffn.n_redundant_experts,\n'
                '        )',
            ),
            (
                '            if isinstance(layer.ffn, DeepseekV4MoE):\n'
                '                example_moe = layer.ffn\n'
                '                self.moe_mlp_layers.append(layer.ffn)\n'
                '                self.moe_layers.append(layer.ffn.experts)\n'
                '\n'
                '        self.num_moe_layers = len(self.moe_layers)\n'
                '        self.extract_moe_parameters(example_moe)',
                '            if isinstance(layer.ffn, DeepseekV4MoE):\n'
                '                if (\n'
                '                    example_moe is None\n'
                '                    or layer.ffn.n_routed_experts > example_moe.n_routed_experts\n'
                '                ):\n'
                '                    example_moe = layer.ffn\n'
                '                self.moe_mlp_layers.append(layer.ffn)\n'
                '                self.moe_layers.append(layer.ffn.experts)\n'
                '\n'
                '        self.num_moe_layers = len(self.moe_layers)\n'
                '        self.extract_moe_parameters(example_moe)',
            ),
            (
                '    def process_weights_after_loading(self) -> None:\n'
                '        self.model.finalize_mhc_broadcast_weights()\n'
                '        config = self.model.vllm_config\n'
                '        if config.engram_config and config.engram_config.use_thp:',
                '    def process_weights_after_loading(self) -> None:\n'
                '        self.model.finalize_mhc_broadcast_weights()\n'
                '        config = self.model.vllm_config\n'
                '        if self.model.engram_disk_offload:\n'
                '            is_dummy = config.load_config.load_format == "dummy"\n'
                '            for layer in islice(\n'
                '                self.model.layers, self.model.start_layer, self.model.end_layer\n'
                '            ):\n'
                '                engram = getattr(layer, "engram", None)\n'
                '                if engram is not None and not is_dummy:\n'
                '                    table = engram.embed_tokens._disk_table\n'
                '                    if table is None or not table.is_bound:\n'
                '                        raise RuntimeError(\n'
                '                            f"Disk-offloaded Engram layer {engram.layer_hash_index} "\n'
                '                            "was not bound to checkpoint files during load_weights"\n'
                '                        )\n'
                '        if (\n'
                '            config.engram_config\n'
                '            and config.engram_config.use_thp\n'
                '            and not config.engram_config.disk_offload\n'
                '        ):',
            ),
        ],
        tag="nvidia/model.py",
    )

    # 6. models/deepseek_v41/nvidia/model_state.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/model_state.py",
        [
            (
                '        if depth > 0:\n'
                '            # Persistent so a captured graph can read it on replay.\n'
                '            self.lookback_token_ids = torch.full(\n'
                '                (max_local_reqs, depth), -1, dtype=torch.int32, device=device\n'
                '            )',
                '        if depth > 0:\n'
                '            # Persistent so a captured graph can read it on replay.\n'
                '            self.lookback_token_ids = torch.full(\n'
                '                (max_local_reqs, depth), -1, dtype=torch.int32, device=device\n'
                '            )\n'
                '        self._disk_engram_stager = None\n'
                '        engram_cfg = vllm_config.engram_config\n'
                '        if engram_cfg is not None and engram_cfg.disk_offload:\n'
                '            from ..common.disk_engram import DiskEngramStager\n'
                '            from ..common.engram import Engram\n'
                '\n'
                '            lang_model = (\n'
                '                model.get_language_model()\n'
                '                if hasattr(model, "get_language_model")\n'
                '                else model\n'
                '            )\n'
                '            backbone = getattr(lang_model, "model", lang_model)\n'
                '            engram_hash = getattr(backbone, "engram_hash", None)\n'
                '            disk_engrams = [\n'
                '                m\n'
                '                for m in backbone.modules()\n'
                '                if isinstance(m, Engram) and m.embed_tokens.disk_offload\n'
                '            ]\n'
                '            if engram_hash is not None and disk_engrams:\n'
                '                self._disk_engram_stager = DiskEngramStager(\n'
                '                    engram_hash=engram_hash,\n'
                '                    engrams=disk_engrams,\n'
                '                    max_tokens=vllm_config.scheduler_config.max_num_batched_tokens,\n'
                '                    device=device,\n'
                '                )',
            ),
            (
                '    def prepare_inputs(\n'
                '        self, input_batch: InputBatch, req_states: RequestState\n'
                '    ) -> dict[str, torch.Tensor | None]:\n'
                '        model_inputs = super().prepare_inputs(input_batch, req_states)\n'
                '        if self.lookback_token_ids is None:\n'
                '            return model_inputs\n'
                '        self._fill_lookback(input_batch, req_states)\n'
                '        model_inputs["lookback_token_ids"] = self.lookback_token_ids\n'
                '        return model_inputs',
                '    def prepare_inputs(\n'
                '        self, input_batch: InputBatch, req_states: RequestState\n'
                '    ) -> dict[str, torch.Tensor | None]:\n'
                '        model_inputs = super().prepare_inputs(input_batch, req_states)\n'
                '        if self.lookback_token_ids is None:\n'
                '            return model_inputs\n'
                '        self._fill_lookback(input_batch, req_states)\n'
                '        if self._disk_engram_stager is not None:\n'
                '            self._disk_engram_stager.stage_step(\n'
                '                input_batch.input_ids,\n'
                '                input_batch.positions,\n'
                '                input_batch.query_start_loc,\n'
                '                self.lookback_token_ids,\n'
                '                num_tokens=input_batch.num_tokens,\n'
                '                num_tokens_after_padding=input_batch.num_tokens_after_padding,\n'
                '                num_reqs=input_batch.num_reqs,\n'
                '            )\n'
                '        model_inputs["lookback_token_ids"] = self.lookback_token_ids\n'
                '        return model_inputs',
            ),
            (
                '    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:\n'
                '        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)\n'
                '        if self.lookback_token_ids is not None:\n'
                '            # The captured graph reads this buffer; replays refill it in place.\n'
                '            self.lookback_token_ids.fill_(-1)\n'
                '            model_inputs["lookback_token_ids"] = self.lookback_token_ids\n'
                '        return model_inputs',
                '    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:\n'
                '        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)\n'
                '        if self._disk_engram_stager is not None:\n'
                '            self._disk_engram_stager.zero_staging(num_tokens)\n'
                '        if self.lookback_token_ids is not None:\n'
                '            # The captured graph reads this buffer; replays refill it in place.\n'
                '            self.lookback_token_ids.fill_(-1)\n'
                '            model_inputs["lookback_token_ids"] = self.lookback_token_ids\n'
                '        return model_inputs',
            ),
        ],
        tag="nvidia/model_state.py",
    )

    # 7a. models/deepseek_v41/quant_config.py
    _patch_file(
        vllm_root / "models/deepseek_v41/quant_config.py",
        [
            (
                'def _mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:\n'
                '    """The method of the MXFP8 linear layers; NVIDIA GPUs choose it in\n'
                '    `nvidia/quantization.py`."""\n'
                '    if current_platform.is_cuda():\n'
                '        from .nvidia.quantization import mxfp8_linear_method_cls\n'
                '\n'
                '        return mxfp8_linear_method_cls()\n'
                '    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod\n'
                '\n'
                '    return ModelOptLinearMethod',
                'def _mxfp8_linear_method_cls(\n'
                '    layer=None, prefix: str = ""\n'
                ') -> type[ModelOptLinearMethod]:\n'
                '    """The method of the MXFP8 linear layers; NVIDIA GPUs choose it in\n'
                '    `nvidia/quantization.py`."""\n'
                '    if current_platform.is_cuda():\n'
                '        from .nvidia.quantization import mxfp8_linear_method_cls\n'
                '\n'
                '        return mxfp8_linear_method_cls(layer=layer, prefix=prefix)\n'
                '    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod\n'
                '\n'
                '    return ModelOptLinearMethod',
            ),
            (
                '            rows, cols = self.weight_block_size\n'
                '            return _mxfp8_linear_method_cls()(\n'
                '                QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic),\n'
                '                CkptCtx(scale_block_size=(rows, cols)),\n'
                '            )',
                '            rows, cols = self.weight_block_size\n'
                '            return _mxfp8_linear_method_cls(layer=layer, prefix=prefix)(\n'
                '                QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic),\n'
                '                CkptCtx(scale_block_size=(rows, cols)),\n'
                '            )',
            ),
            (
                '                return _mxfp4_moe_method(layer.moe_config)',
                '                if current_platform.is_cuda():\n'
                '                    from .nvidia.fitq_moe import maybe_fitq_hybrid_moe_method\n'
                '\n'
                '                    fitq_method = maybe_fitq_hybrid_moe_method(\n'
                '                        layer.moe_config, prefix\n'
                '                    )\n'
                '                    if fitq_method is not None:\n'
                '                        return fitq_method\n'
                '                return _mxfp4_moe_method(layer.moe_config)',
            ),
        ],
        tag="quant_config.py",
    )

    # 7b. models/deepseek_v41/nvidia/quantization.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/quantization.py",
        [
            (
                'import functools\n'
                'from typing import TYPE_CHECKING, Any',
                'import functools\n'
                'import os\n'
                'from typing import TYPE_CHECKING, Any',
            ),
            (
                'def mxfp8_linear_as_bf16() -> bool:',
                'def sm80_mxfp8_mode() -> str:\n'
                '    """SM80 dense MXFP8 VRAM diet mode via `VLLM_DSV41_SM80_MXFP8_MODE`.\n'
                '\n'
                '    - `stock` (default): upstream BF16 + packed FP8 GEMV double copy.\n'
                '    - `bf16` (or `no_gemv`): BF16 only (`pack_for_gemv` disabled, -3.53 GiB/GPU).\n'
                '    - `marlin`: BF16 (no GEMV) for `wo_a` only; Marlin W8A16 FP8 for all\n'
                '      other MXFP8 linear layers (-~8.5 GiB/GPU).\n'
                '    """\n'
                '    mode = os.environ.get("VLLM_DSV41_SM80_MXFP8_MODE", "stock").strip().lower()\n'
                '    if mode == "no_gemv":\n'
                '        mode = "bf16"\n'
                '    if mode not in ("stock", "bf16", "marlin"):\n'
                '        raise ValueError(\n'
                '            f"Invalid VLLM_DSV41_SM80_MXFP8_MODE={mode!r}; "\n'
                '            "expected one of stock, bf16, no_gemv, marlin."\n'
                '        )\n'
                '    return mode\n'
                '\n'
                '\n'
                'def _is_wo_a_layer(layer: Any, prefix: str) -> bool:\n'
                '    return (\n'
                '        prefix.endswith(".wo_a")\n'
                '        or prefix == "wo_a"\n'
                '        or type(layer).__name__ == "DeepseekV4GroupedWoA"\n'
                '        or getattr(layer, "bmm_batch_size", None) is not None\n'
                '    )\n'
                '\n'
                '\n'
                'def mxfp8_linear_as_bf16(layer: Any = None, prefix: str = "") -> bool:',
            ),
            (
                '    if current_platform.is_device_capability(80):\n'
                '        return True',
                '    if current_platform.is_device_capability(80):\n'
                '        if sm80_mxfp8_mode() == "marlin":\n'
                '            return _is_wo_a_layer(layer, prefix)\n'
                '        return True',
            ),
            (
                '            packed = None\n'
                '            if self.config.bmm_batch_size is None:\n'
                '                packed = pack_for_gemv(weight.data, scales.data)',
                '            packed = None\n'
                '            use_gemv = (\n'
                '                not current_platform.is_device_capability(80)\n'
                '                or sm80_mxfp8_mode() == "stock"\n'
                '            )\n'
                '            if use_gemv and self.config.bmm_batch_size is None:\n'
                '                packed = pack_for_gemv(weight.data, scales.data)',
            ),
            (
                'def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:\n'
                '    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""\n'
                '    if mxfp8_linear_as_bf16():\n'
                '        return bf16_mxfp8_linear_method_cls()',
                'def mxfp8_linear_method_cls(\n'
                '    layer: Any = None, prefix: str = ""\n'
                ') -> type[ModelOptLinearMethod]:\n'
                '    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""\n'
                '    if mxfp8_linear_as_bf16(layer=layer, prefix=prefix):\n'
                '        return bf16_mxfp8_linear_method_cls()',
            ),
        ],
        tag="nvidia/quantization.py",
    )

    # 8a. models/deepseek_v41/nvidia/ops/mhc.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/ops/mhc.py",
        [
            (
                'from functools import cache, partial\n'
                'from typing import TYPE_CHECKING, cast',
                'import os\n'
                'from functools import cache, partial\n'
                'from typing import TYPE_CHECKING, cast',
            ),
            (
                '    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm\n'
                '    return comm is not None and not comm.disabled and comm.fully_connected',
                '    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm\n'
                '    allow_pcie_p2p = os.environ.get("VLLM_DSV41_ALLOW_PCIE_P2P", "0") == "1"\n'
                '    return (\n'
                '        comm is not None\n'
                '        and not comm.disabled\n'
                '        and (comm.fully_connected or (allow_pcie_p2p and tp_size == 2))\n'
                '    )',
            ),
        ],
        tag="nvidia/ops/mhc.py",
    )

    # 8b. models/deepseek_v41/nvidia/specialized_decode/ampere/columns.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/specialized_decode/ampere/columns.py",
        [
            (
                'from typing import TYPE_CHECKING, cast',
                'import os\nfrom typing import TYPE_CHECKING, cast',
            ),
            (
                '    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm\n'
                '    return comm is not None and not comm.disabled and comm.fully_connected',
                '    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm\n'
                '    allow_pcie_p2p = os.environ.get("VLLM_DSV41_ALLOW_PCIE_P2P", "0") == "1"\n'
                '    tp_size = vllm_config.parallel_config.tensor_parallel_size\n'
                '    return (\n'
                '        comm is not None\n'
                '        and not comm.disabled\n'
                '        and (comm.fully_connected or (allow_pcie_p2p and tp_size == 2))\n'
                '    )',
            ),
        ],
        tag="ampere/columns.py",
    )

    # 9a. models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py",
        [
            (
                '        # The most CTAs a call launches, one per SM (see the module docstring).\n'
                '        self.ctas = current_platform.num_compute_units(device.index)',
                '        # The most CTAs a call launches, one per SM (see the module docstring).\n'
                '        # Sync MIN across ranks for asymmetric SM GPUs (e.g. 126 vs 108 SMs).\n'
                '        local_ctas = current_platform.num_compute_units(device.index)\n'
                '        cta_min = torch.tensor([local_ctas], dtype=torch.int32, device=device)\n'
                '        dist.all_reduce(cta_min, op=dist.ReduceOp.MIN, group=group)\n'
                '        self.ctas = int(cta_min.item())',
            ),
        ],
        tag="ampere/all_reduce.py",
    )

    # 9b. models/deepseek_v41/nvidia/specialized_decode/ampere/all_gather.py
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/specialized_decode/ampere/all_gather.py",
        [
            (
                '        # The most CTAs a call launches, one per SM (see the module docstring).\n'
                '        self.ctas = current_platform.num_compute_units(device.index)',
                '        # The most CTAs a call launches, one per SM (see the module docstring).\n'
                '        # Sync MIN across ranks for asymmetric SM GPUs (e.g. 126 vs 108 SMs).\n'
                '        local_ctas = current_platform.num_compute_units(device.index)\n'
                '        cta_min = torch.tensor([local_ctas], dtype=torch.int32, device=device)\n'
                '        dist.all_reduce(cta_min, op=dist.ReduceOp.MIN, group=group)\n'
                '        self.ctas = int(cta_min.item())',
            ),
        ],
        tag="ampere/all_gather.py",
    )

    # 10. model_executor/layers/fused_moe/router/dsv4_topk.py
    # Allow non-uniform / REAP-pruned expert counts (e.g. 160..256) to use the
    # native Triton _dsv4_topk_kernel (which already masks expert_offsets < NUM_EXPERTS
    # with BLOCK_N = next_power_of_2(num_experts)) instead of falling through to
    # C++ topkGatingSoftplusSqrtKernelLauncher which rejects expert counts like 224.
    _patch_file(
        vllm_root / "model_executor/layers/fused_moe/router/dsv4_topk.py",
        [
            (
                '        and gating_output.shape[1] in (256, 384)\n',
                '        and _TOPK <= gating_output.shape[1] <= 512\n',
            ),
        ],
        tag="router/dsv4_topk.py",
    )

    # 11a. v1/worker/gpu/sample/penalties.py
    # Support output-only sliding-window `repeat_last_n` passed via
    # `sampling_params.extra_args["repeat_last_n"]` (or top-level `repeat_last_n`
    # in OpenAI protocols via 11b/11c):
    #   - omitted or < 0 (-1): stock vLLM behavior (`prompt_bin_mask | output_bin_mask`)
    #   - 0: disable repetition_penalty (llama.cpp convention)
    #   - N > 0: apply repetition_penalty ONLY to the last N generated output tokens
    #     `all_token_ids[max(prompt_len, total_len - N) : total_len]` (+ current-step
    #     draft tokens), never penalizing prompt tokens (`prompt_bin_mask` skipped).
    _patch_file(
        vllm_root / "v1/worker/gpu/sample/penalties.py",
        [
            (
                '        # Initialize repetition penalty manually because 0 is an invalid value for it.\n'
                '        self.repetition_penalty.np.fill(1.0)\n'
                '        self.repetition_penalty.copy_to_uva()\n'
                '\n'
                '        # Statistics for penalties.\n'
                '        self.prompt_bin_mask = torch.zeros(\n'
                '            max_num_reqs, cdiv(vocab_size, 32), dtype=torch.int32, device=self.device\n'
                '        )',
                '        self.repeat_last_n = UvaBackedTensor(max_num_reqs, dtype=torch.int32)\n'
                '        self.repeat_last_n.np.fill(-1)\n'
                '        self.repeat_last_n.copy_to_uva()\n'
                '\n'
                '        # Initialize repetition penalty manually because 0 is an invalid value for it.\n'
                '        self.repetition_penalty.np.fill(1.0)\n'
                '        self.repetition_penalty.copy_to_uva()\n'
                '\n'
                '        # Statistics for penalties.\n'
                '        self.prompt_bin_mask = torch.zeros(\n'
                '            max_num_reqs, cdiv(vocab_size, 32), dtype=torch.int32, device=self.device\n'
                '        )\n'
                '        self.window_bin_mask = torch.zeros(\n'
                '            max_num_reqs, cdiv(vocab_size, 32), dtype=torch.int32, device=self.device\n'
                '        )',
            ),
            (
                '    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:\n'
                '        self.repetition_penalty.np[req_idx] = sampling_params.repetition_penalty\n'
                '        self.frequency_penalty.np[req_idx] = sampling_params.frequency_penalty\n'
                '        self.presence_penalty.np[req_idx] = sampling_params.presence_penalty\n'
                '\n'
                '        do_penalty = use_penalty(sampling_params)\n'
                '        self.use_penalty[req_idx] = do_penalty\n'
                '        if do_penalty:\n'
                '            self._new_penalties_reqs.append(req_idx)\n'
                '        return do_penalty',
                '    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:\n'
                '        self.repetition_penalty.np[req_idx] = sampling_params.repetition_penalty\n'
                '        self.frequency_penalty.np[req_idx] = sampling_params.frequency_penalty\n'
                '        self.presence_penalty.np[req_idx] = sampling_params.presence_penalty\n'
                '        rln = _parse_repeat_last_n(sampling_params)\n'
                '        self.repeat_last_n.np[req_idx] = rln\n'
                '\n'
                '        do_penalty = use_penalty(sampling_params)\n'
                '        self.use_penalty[req_idx] = do_penalty\n'
                '        if do_penalty:\n'
                '            self._new_penalties_reqs.append(req_idx)\n'
                '        return do_penalty',
            ),
            (
                '        self.repetition_penalty.copy_to_uva()\n'
                '        self.frequency_penalty.copy_to_uva()\n'
                '        self.presence_penalty.copy_to_uva()\n'
                '\n'
                '    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:\n'
                '        if not np.any(self.use_penalty[ctx.idx_mapping_np]):\n'
                '            # No request uses penalties. Skip the kernel launch.\n'
                '            return logits\n'
                '\n'
                '        apply_penalties(\n'
                '            logits,\n'
                '            ctx.expanded_idx_mapping,\n'
                '            ctx.input_ids,\n'
                '            ctx.expanded_local_pos,\n'
                '            self.repetition_penalty.gpu,\n'
                '            self.frequency_penalty.gpu,\n'
                '            self.presence_penalty.gpu,\n'
                '            self.prompt_bin_mask,\n'
                '            self.output_bin_counts,\n'
                '        )\n'
                '        return logits',
                '        self.repetition_penalty.copy_to_uva()\n'
                '        self.frequency_penalty.copy_to_uva()\n'
                '        self.presence_penalty.copy_to_uva()\n'
                '        self.repeat_last_n.copy_to_uva()\n'
                '\n'
                '    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:\n'
                '        if not np.any(self.use_penalty[ctx.idx_mapping_np]):\n'
                '            # No request uses penalties. Skip the kernel launch.\n'
                '            return logits\n'
                '\n'
                '        active_rln = self.repeat_last_n.np[ctx.idx_mapping_np]\n'
                '        active_rp = self.repetition_penalty.np[ctx.idx_mapping_np]\n'
                '        win_active = (active_rln > 0) & (active_rp != 1.0)\n'
                '        if np.any(win_active):\n'
                '            max_rln = int(active_rln[win_active].max())\n'
                '            max_seq = int(ctx.seq_lens_upper_bound_np[win_active].max())\n'
                '            build_window_mask(\n'
                '                ctx.idx_mapping,\n'
                '                self.repeat_last_n.gpu,\n'
                '                self.req_states.all_token_ids.gpu,\n'
                '                self.req_states.prompt_len.gpu,\n'
                '                self.req_states.total_len.gpu,\n'
                '                self.window_bin_mask,\n'
                '                self.req_states.vocab_size,\n'
                '                min(max_rln, max_seq),\n'
                '            )\n'
                '\n'
                '        apply_penalties(\n'
                '            logits,\n'
                '            ctx.expanded_idx_mapping,\n'
                '            ctx.input_ids,\n'
                '            ctx.expanded_local_pos,\n'
                '            self.repetition_penalty.gpu,\n'
                '            self.frequency_penalty.gpu,\n'
                '            self.presence_penalty.gpu,\n'
                '            self.repeat_last_n.gpu,\n'
                '            self.prompt_bin_mask,\n'
                '            self.window_bin_mask,\n'
                '            self.output_bin_counts,\n'
                '        )\n'
                '        return logits',
            ),
            (
                '    repetition_penalty_ptr,\n'
                '    frequency_penalty_ptr,\n'
                '    presence_penalty_ptr,\n'
                '    prompt_bin_mask_ptr,\n'
                '    prompt_bin_mask_stride,\n'
                '    output_bin_counts_ptr,\n'
                '    output_bin_counts_stride,\n'
                '    vocab_size,\n'
                '    BLOCK_SIZE: tl.constexpr,\n'
                '):\n'
                '    token_idx = tl.program_id(0).to(tl.int64)\n'
                '    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)\n'
                '    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)\n'
                '    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)\n'
                '    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)\n'
                '\n'
                '    use_rep_penalty = rep_penalty != 1.0',
                '    repetition_penalty_ptr,\n'
                '    frequency_penalty_ptr,\n'
                '    presence_penalty_ptr,\n'
                '    repeat_last_n_ptr,\n'
                '    prompt_bin_mask_ptr,\n'
                '    prompt_bin_mask_stride,\n'
                '    window_bin_mask_ptr,\n'
                '    window_bin_mask_stride,\n'
                '    output_bin_counts_ptr,\n'
                '    output_bin_counts_stride,\n'
                '    vocab_size,\n'
                '    BLOCK_SIZE: tl.constexpr,\n'
                '):\n'
                '    token_idx = tl.program_id(0).to(tl.int64)\n'
                '    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)\n'
                '    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)\n'
                '    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)\n'
                '    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)\n'
                '    rln = tl.load(repeat_last_n_ptr + req_state_idx)\n'
                '\n'
                '    use_rep_penalty = (rep_penalty != 1.0) and (rln != 0)',
            ),
            (
                '    # Apply repetition penalties.\n'
                '    if use_rep_penalty:\n'
                '        packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)\n'
                '        packed_mask = tl.load(\n'
                '            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,\n'
                '            mask=packed_block < tl.cdiv(vocab_size, 32),\n'
                '            other=0,\n'
                '        )\n'
                '        prompt_bin_mask = (packed_mask[:, None] >> (tl.arange(0, 32)[None, :])) & 1\n'
                '        prompt_bin_mask = prompt_bin_mask.to(tl.int1)\n'
                '        prompt_bin_mask = prompt_bin_mask.reshape(BLOCK_SIZE)\n'
                '\n'
                '        # If token appears in prompt or output, apply, otherwise use 1.0 for no-op.\n'
                '        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)\n'
                '        # If logits are positive, divide by penalty, otherwise multiply by penalty.\n'
                '        logits *= tl.where(logits > 0, 1.0 / scale, scale)',
                '    # Apply repetition penalties.\n'
                '    if use_rep_penalty:\n'
                '        packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)\n'
                '        if rln > 0:\n'
                '            packed_win = tl.load(\n'
                '                window_bin_mask_ptr\n'
                '                + req_state_idx * window_bin_mask_stride\n'
                '                + packed_block,\n'
                '                mask=packed_block < tl.cdiv(vocab_size, 32),\n'
                '                other=0,\n'
                '            )\n'
                '            rep_mask = (packed_win[:, None] >> (tl.arange(0, 32)[None, :])) & 1\n'
                '            rep_mask = rep_mask.to(tl.int1).reshape(BLOCK_SIZE)\n'
                '            for prev_pos in tl.range(pos):\n'
                '                prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)\n'
                '                rep_mask = rep_mask | (block == prev_token)\n'
                '        else:\n'
                '            packed_mask = tl.load(\n'
                '                prompt_bin_mask_ptr\n'
                '                + req_state_idx * prompt_bin_mask_stride\n'
                '                + packed_block,\n'
                '                mask=packed_block < tl.cdiv(vocab_size, 32),\n'
                '                other=0,\n'
                '            )\n'
                '            prompt_bin_mask = (\n'
                '                packed_mask[:, None] >> (tl.arange(0, 32)[None, :])\n'
                '            ) & 1\n'
                '            prompt_bin_mask = prompt_bin_mask.to(tl.int1)\n'
                '            prompt_bin_mask = prompt_bin_mask.reshape(BLOCK_SIZE)\n'
                '            rep_mask = prompt_bin_mask | output_bin_mask\n'
                '\n'
                '        # If token appears in repetition mask, apply, otherwise use 1.0 for no-op.\n'
                '        scale = tl.where(rep_mask, rep_penalty, 1.0)\n'
                '        # If logits are positive, divide by penalty, otherwise multiply by penalty.\n'
                '        logits *= tl.where(logits > 0, 1.0 / scale, scale)',
            ),
            (
                'def apply_penalties(\n'
                '    logits: torch.Tensor,\n'
                '    expanded_idx_mapping: torch.Tensor,\n'
                '    token_ids: torch.Tensor,\n'
                '    expanded_local_pos: torch.Tensor,\n'
                '    repetition_penalty: torch.Tensor,\n'
                '    frequency_penalty: torch.Tensor,\n'
                '    presence_penalty: torch.Tensor,\n'
                '    prompt_bin_mask: torch.Tensor,\n'
                '    output_bin_counts: torch.Tensor,\n'
                ') -> None:\n'
                '    num_tokens, vocab_size = logits.shape\n'
                '    grid = lambda meta: (num_tokens, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))\n'
                '    _penalties_kernel[grid](\n'
                '        logits,\n'
                '        logits.stride(0),\n'
                '        expanded_idx_mapping,\n'
                '        token_ids,\n'
                '        expanded_local_pos,\n'
                '        repetition_penalty,\n'
                '        frequency_penalty,\n'
                '        presence_penalty,\n'
                '        prompt_bin_mask,\n'
                '        prompt_bin_mask.stride(0),\n'
                '        output_bin_counts,\n'
                '        output_bin_counts.stride(0),\n'
                '        vocab_size,\n'
                '    )',
                '@triton.jit\n'
                'def _clear_window_mask_kernel(\n'
                '    idx_mapping_ptr,\n'
                '    repeat_last_n_ptr,\n'
                '    window_bin_mask_ptr,\n'
                '    window_bin_mask_stride,\n'
                '    mask_cols,\n'
                '    BLOCK_SIZE: tl.constexpr,\n'
                '):\n'
                '    req_id = tl.program_id(0)\n'
                '    block_idx = tl.program_id(1)\n'
                '    req_state_idx = tl.load(idx_mapping_ptr + req_id)\n'
                '    if req_state_idx < 0:\n'
                '        return\n'
                '    rln = tl.load(repeat_last_n_ptr + req_state_idx)\n'
                '    if rln <= 0:\n'
                '        return\n'
                '    cols = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n'
                '    mask = cols < mask_cols\n'
                '    tl.store(\n'
                '        window_bin_mask_ptr + req_state_idx * window_bin_mask_stride + cols,\n'
                '        0,\n'
                '        mask=mask,\n'
                '    )\n'
                '\n'
                '\n'
                '@triton.jit\n'
                'def _fill_window_mask_kernel(\n'
                '    idx_mapping_ptr,\n'
                '    repeat_last_n_ptr,\n'
                '    all_token_ids_ptr,\n'
                '    all_token_ids_stride,\n'
                '    prompt_len_ptr,\n'
                '    total_len_ptr,\n'
                '    window_bin_mask_ptr,\n'
                '    window_bin_mask_stride,\n'
                '    vocab_size,\n'
                '    BLOCK_SIZE: tl.constexpr,\n'
                '):\n'
                '    req_id = tl.program_id(0)\n'
                '    block_idx = tl.program_id(1)\n'
                '    req_state_idx = tl.load(idx_mapping_ptr + req_id)\n'
                '    if req_state_idx < 0:\n'
                '        return\n'
                '    rln = tl.load(repeat_last_n_ptr + req_state_idx)\n'
                '    if rln <= 0:\n'
                '        return\n'
                '    prompt_len = tl.load(prompt_len_ptr + req_state_idx)\n'
                '    total_len = tl.load(total_len_ptr + req_state_idx)\n'
                '    if total_len <= prompt_len:\n'
                '        return\n'
                '    win_start = tl.maximum(prompt_len, total_len - rln)\n'
                '    offs = win_start + block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n'
                '    mask = offs < total_len\n'
                '    toks = tl.load(\n'
                '        all_token_ids_ptr + req_state_idx * all_token_ids_stride + offs,\n'
                '        mask=mask,\n'
                '        other=-1,\n'
                '    )\n'
                '    valid = mask & (toks >= 0) & (toks < vocab_size)\n'
                '    idx = toks // 32\n'
                '    bit_idx = toks % 32\n'
                '    bit = tl.full((BLOCK_SIZE,), 1, tl.int32) << bit_idx\n'
                '    tl.atomic_or(\n'
                '        window_bin_mask_ptr + req_state_idx * window_bin_mask_stride + idx,\n'
                '        bit,\n'
                '        mask=valid,\n'
                '    )\n'
                '\n'
                '\n'
                'def build_window_mask(\n'
                '    idx_mapping: torch.Tensor,\n'
                '    repeat_last_n: torch.Tensor,\n'
                '    all_token_ids: torch.Tensor,\n'
                '    prompt_len: torch.Tensor,\n'
                '    total_len: torch.Tensor,\n'
                '    window_bin_mask: torch.Tensor,\n'
                '    vocab_size: int,\n'
                '    max_win: int,\n'
                ') -> None:\n'
                '    num_reqs = idx_mapping.shape[0]\n'
                '    mask_cols = window_bin_mask.shape[1]\n'
                '    clear_block = 1024\n'
                '    _clear_window_mask_kernel[(num_reqs, triton.cdiv(mask_cols, clear_block))](\n'
                '        idx_mapping,\n'
                '        repeat_last_n,\n'
                '        window_bin_mask,\n'
                '        window_bin_mask.stride(0),\n'
                '        mask_cols,\n'
                '        BLOCK_SIZE=clear_block,\n'
                '    )\n'
                '    if max_win > 0:\n'
                '        fill_block = 256\n'
                '        _fill_window_mask_kernel[(num_reqs, triton.cdiv(max_win, fill_block))](\n'
                '            idx_mapping,\n'
                '            repeat_last_n,\n'
                '            all_token_ids,\n'
                '            all_token_ids.stride(0),\n'
                '            prompt_len,\n'
                '            total_len,\n'
                '            window_bin_mask,\n'
                '            window_bin_mask.stride(0),\n'
                '            vocab_size,\n'
                '            BLOCK_SIZE=fill_block,\n'
                '        )\n'
                '\n'
                '\n'
                'def apply_penalties(\n'
                '    logits: torch.Tensor,\n'
                '    expanded_idx_mapping: torch.Tensor,\n'
                '    token_ids: torch.Tensor,\n'
                '    expanded_local_pos: torch.Tensor,\n'
                '    repetition_penalty: torch.Tensor,\n'
                '    frequency_penalty: torch.Tensor,\n'
                '    presence_penalty: torch.Tensor,\n'
                '    repeat_last_n: torch.Tensor,\n'
                '    prompt_bin_mask: torch.Tensor,\n'
                '    window_bin_mask: torch.Tensor,\n'
                '    output_bin_counts: torch.Tensor,\n'
                ') -> None:\n'
                '    num_tokens, vocab_size = logits.shape\n'
                '    grid = lambda meta: (num_tokens, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))\n'
                '    _penalties_kernel[grid](\n'
                '        logits,\n'
                '        logits.stride(0),\n'
                '        expanded_idx_mapping,\n'
                '        token_ids,\n'
                '        expanded_local_pos,\n'
                '        repetition_penalty,\n'
                '        frequency_penalty,\n'
                '        presence_penalty,\n'
                '        repeat_last_n,\n'
                '        prompt_bin_mask,\n'
                '        prompt_bin_mask.stride(0),\n'
                '        window_bin_mask,\n'
                '        window_bin_mask.stride(0),\n'
                '        output_bin_counts,\n'
                '        output_bin_counts.stride(0),\n'
                '        vocab_size,\n'
                '    )',
            ),
            (
                'def use_penalty(sampling_params: SamplingParams) -> bool:\n'
                '    return (\n'
                '        sampling_params.repetition_penalty != 1.0\n'
                '        or sampling_params.frequency_penalty != 0.0\n'
                '        or sampling_params.presence_penalty != 0.0\n'
                '    )',
                'def _parse_repeat_last_n(sampling_params: SamplingParams) -> int:\n'
                '    if not sampling_params.extra_args:\n'
                '        return -1\n'
                '    raw = sampling_params.extra_args.get("repeat_last_n")\n'
                '    if raw is None:\n'
                '        return -1\n'
                '    return max(-1, min(int(raw), 2_147_483_647))\n'
                '\n'
                '\n'
                'def use_penalty(sampling_params: SamplingParams) -> bool:\n'
                '    rln = _parse_repeat_last_n(sampling_params)\n'
                '    return (\n'
                '        (sampling_params.repetition_penalty != 1.0 and rln != 0)\n'
                '        or sampling_params.frequency_penalty != 0.0\n'
                '        or sampling_params.presence_penalty != 0.0\n'
                '    )',
            ),
        ],
        tag="sample/penalties.py",
    )

    # 11b. entrypoints/openai/chat_completion/protocol.py
    # Accept optional top-level `repeat_last_n` and forward via `extra_args`.
    _patch_file(
        vllm_root / "entrypoints/openai/chat_completion/protocol.py",
        [
            (
                '    # --8<-- [start:chat-completion-sampling-params]\n'
                '    use_beam_search: bool = False\n'
                '    top_k: int | None = None\n'
                '    min_p: float | None = None\n'
                '    repetition_penalty: float | None = None',
                '    # --8<-- [start:chat-completion-sampling-params]\n'
                '    use_beam_search: bool = False\n'
                '    top_k: int | None = None\n'
                '    min_p: float | None = None\n'
                '    repetition_penalty: float | None = None\n'
                '    repeat_last_n: int | None = None',
            ),
            (
                '        extra_args: dict[str, Any] = self.vllm_xargs if self.vllm_xargs else {}\n'
                '        if self.kv_transfer_params:\n'
                '            # Pass in kv_transfer_params via extra_args\n'
                '            extra_args["kv_transfer_params"] = self.kv_transfer_params\n'
                '        if self.ec_transfer_params:\n'
                '            # Pass in ec_transfer_params via extra_args\n'
                '            extra_args["ec_transfer_params"] = self.ec_transfer_params',
                '        extra_args: dict[str, Any] = dict(self.vllm_xargs) if self.vllm_xargs else {}\n'
                '        if self.repeat_last_n is not None:\n'
                '            extra_args["repeat_last_n"] = self.repeat_last_n\n'
                '        if self.kv_transfer_params:\n'
                '            # Pass in kv_transfer_params via extra_args\n'
                '            extra_args["kv_transfer_params"] = self.kv_transfer_params\n'
                '        if self.ec_transfer_params:\n'
                '            # Pass in ec_transfer_params via extra_args\n'
                '            extra_args["ec_transfer_params"] = self.ec_transfer_params',
            ),
        ],
        tag="chat_completion/protocol.py",
    )

    # 11c. entrypoints/openai/completion/protocol.py
    _patch_file(
        vllm_root / "entrypoints/openai/completion/protocol.py",
        [
            (
                '    # --8<-- [start:completion-sampling-params]\n'
                '    use_beam_search: bool = False\n'
                '    top_k: int | None = None\n'
                '    min_p: float | None = None\n'
                '    repetition_penalty: float | None = None',
                '    # --8<-- [start:completion-sampling-params]\n'
                '    use_beam_search: bool = False\n'
                '    top_k: int | None = None\n'
                '    min_p: float | None = None\n'
                '    repetition_penalty: float | None = None\n'
                '    repeat_last_n: int | None = None',
            ),
            (
                '        extra_args: dict[str, Any] = self.vllm_xargs if self.vllm_xargs else {}\n'
                '        if self.kv_transfer_params:\n'
                '            # Pass in kv_transfer_params via extra_args\n'
                '            extra_args["kv_transfer_params"] = self.kv_transfer_params\n'
                '        if self.ec_transfer_params:\n'
                '            # Pass in ec_transfer_params via extra_args\n'
                '            extra_args["ec_transfer_params"] = self.ec_transfer_params',
                '        extra_args: dict[str, Any] = dict(self.vllm_xargs) if self.vllm_xargs else {}\n'
                '        if self.repeat_last_n is not None:\n'
                '            extra_args["repeat_last_n"] = self.repeat_last_n\n'
                '        if self.kv_transfer_params:\n'
                '            # Pass in kv_transfer_params via extra_args\n'
                '            extra_args["kv_transfer_params"] = self.kv_transfer_params\n'
                '        if self.ec_transfer_params:\n'
                '            # Pass in ec_transfer_params via extra_args\n'
                '            extra_args["ec_transfer_params"] = self.ec_transfer_params',
            ),
        ],
        tag="completion/protocol.py",
    )

    # 12. Install FITQ MoE module (and local _fitq_C.so if present alongside patches)
    dst_fitq = vllm_root / "models/deepseek_v41/nvidia/fitq_moe.py"
    src_fitq = patch_dir / "dsv41_fitq_moe.py"
    fitq_text = src_fitq.read_text(encoding="utf-8")
    ast.parse(fitq_text, filename=str(dst_fitq))
    shutil.copy2(src_fitq, dst_fitq)
    print(f"  installed: {dst_fitq.relative_to(vllm_root)}")

    src_fitq_so = patch_dir / "_fitq_C.so"
    if src_fitq_so.is_file():
        dst_fitq_so = vllm_root / "models/deepseek_v41/nvidia/_fitq_C.so"
        shutil.copy2(src_fitq_so, dst_fitq_so)
        print(f"  installed: {dst_fitq_so.relative_to(vllm_root)}")

    # 13. models/deepseek_v41/nvidia/dspark.py
    # DSparkDeepseekV4ForCausalLM has `has_own_embed_tokens = False` and
    # `has_own_lm_head = False`, skips non-mtp.* weights, and immediately aliases
    # target's embed_tokens and lm_head in load_dspark_model(). Avoid allocating
    # duplicate throwaway copies (~1.23 GiB/GPU transient peak).
    _patch_file(
        vllm_root / "models/deepseek_v41/nvidia/dspark.py",
        [
            (
                '        # Shared with the target (aliased by the speculator\'s loading utility).\n'
                '        self.embed_tokens = VocabParallelEmbedding(\n'
                '            config.vocab_size,\n'
                '            config.hidden_size,\n'
                '            prefix=maybe_prefix(prefix, "embed_tokens"),\n'
                '        )',
                '        # Shared with the target (aliased by the speculator\'s loading utility);\n'
                '        # avoid allocating a throwaway 632 MiB/GPU duplicate before aliasing.\n'
                '        self.embed_tokens: VocabParallelEmbedding | None = None',
            ),
            (
                '        # Shared with the target (aliased by the speculator\'s load utility).\n'
                '        self.lm_head = ParallelLMHead(\n'
                '            self.config.vocab_size,\n'
                '            self.config.hidden_size,\n'
                '            prefix=maybe_prefix(prefix, "lm_head"),\n'
                '        )',
                '        # Shared with the target (aliased by the speculator\'s load utility);\n'
                '        # avoid allocating a throwaway 632 MiB/GPU duplicate before aliasing.\n'
                '        self.lm_head: ParallelLMHead | None = None',
            ),
        ],
        tag="nvidia/dspark.py",
    )

    # 14. device_allocator/__init__.py + v1/worker/gpu_worker.py + v1/worker/gpu/model_runner.py
    # (a) Register deferrable CuMemAllocator tag "fitq" for FITQ expert pools
    #     (~54.6 GiB/rank): automatically discarded with 0 B CPU backup on sleep,
    #     stays unmapped during `wake_up(tags=["weights"])` + `layerwise` safetensors
    #     reload (leaving ~55 GiB free VRAM so `materialize_layer` never OOMs), then
    #     remapped and refilled in place via O_DIRECT right before `wake_up(kv_cache)`.
    # (b) Split the `weights` CuMemAllocator MemPool between target model load
    #     and draft/speculator load so `CuMemAllocator._trim()` reclaims ~7 GiB
    #     of freed target PWAL blocks (PyTorch #145168) before DSpark loads.
    _patch_file(
        vllm_root / "device_allocator/__init__.py",
        [
            (
                'DEFERRABLE_TAGS: tuple[str, ...] = ("weights", "kv_cache")',
                'DEFERRABLE_TAGS: tuple[str, ...] = ("weights", "kv_cache", "fitq")',
            ),
        ],
        tag="device_allocator/__init__.py",
    )

    _patch_file(
        vllm_root / "v1/worker/gpu_worker.py",
        [
            (
                '    def _discardable_parameters(self, model: nn.Module) -> set[int]:\n'
                '        """Storage of the parameters the weight update rewrites."""\n'
                '        storage = {\n'
                '            name: parameter.untyped_storage().data_ptr()\n'
                '            for name, parameter in self._get_sleep_parameters(model).items()\n'
                '        }',
                '    def _discardable_parameters(self, model: nn.Module) -> set[int]:\n'
                '        """Storage of the parameters the weight update rewrites."""\n'
                '        storage = {\n'
                '            name: parameter.untyped_storage().data_ptr()\n'
                '            for name, parameter in self._get_sleep_parameters(model).items()\n'
                '        }\n'
                '        for bname, buf in model.named_buffers():\n'
                '            if (\n'
                '                bname.endswith(".fitq_expert_pool")\n'
                '                and buf is not None\n'
                '                and buf.numel() > 0\n'
                '            ):\n'
                '                storage[bname] = buf.untyped_storage().data_ptr()',
            ),
            (
                '    def load_model(self, *, load_dummy_weights: bool = False) -> None:\n'
                '        with (\n'
                '            self._maybe_get_memory_pool_context(tag="weights"),\n'
                '            set_current_vllm_config(self.vllm_config),\n'
                '            self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),\n'
                '            self._external_weight_charges.track(),\n'
                '        ):\n'
                '            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)',
                '    def load_model(self, *, load_dummy_weights: bool = False) -> None:\n'
                '        with (\n'
                '            set_current_vllm_config(self.vllm_config),\n'
                '            self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),\n'
                '            self._external_weight_charges.track(),\n'
                '        ):\n'
                '            self.model_runner.load_model(\n'
                '                load_dummy_weights=load_dummy_weights,\n'
                '                _weights_pool_factory=lambda: self._maybe_get_memory_pool_context(\n'
                '                    tag="weights"\n'
                '                ),\n'
                '            )',
            ),
            (
                '        with kv_cache_loan, set_current_vllm_config(self.vllm_config):\n'
                '            self.model_runner.reload_weights(\n'
                '                weights_iterator, weights_path, is_checkpoint_format\n'
                '            )',
                '        with kv_cache_loan, set_current_vllm_config(self.vllm_config):\n'
                '            self.model_runner.reload_weights(\n'
                '                weights_iterator, weights_path, is_checkpoint_format\n'
                '            )\n'
                '            if weights_iterator is None:\n'
                '                import gc as _gc\n'
                '                from vllm.models.deepseek_v41.nvidia.fitq_moe import (\n'
                '                    reload_all_fitq_pools_inplace,\n'
                '                )\n'
                '\n'
                '                _gc.collect()\n'
                '                torch.accelerator.empty_cache()\n'
                '                if self.vllm_config.model_config.enable_cumem_allocator:\n'
                '                    self.sleep_mode_backend.resume(["fitq"])\n'
                '                reload_all_fitq_pools_inplace(self.model_runner.get_model())\n'
                '                _gc.collect()\n'
                '                torch.accelerator.empty_cache()',
            ),
        ],
        tag="v1/worker/gpu_worker.py",
    )

    # 14c. model_executor/layers/quantization/mxfp4.py
    # During layerwise reload_weights, Mxfp4MoEMethod._setup_kernel runs on
    # temporary tensors that _copy_and_restore_kernel_tensors copies in place
    # back into the permanent CuMemAllocator tensors. Rebuilding moe_kernel on
    # reload pins the temporary scales/workspaces on `self.moe_quant_config`,
    # leaking ~500 MiB/cycle and leaving stale pointers outside CuMemAllocator.
    _patch_file(
        vllm_root / "model_executor/layers/quantization/mxfp4.py",
        [
            (
                '        # Build quant config\n'
                '        self._build_moe_kernel(layer)',
                '        # Build quant config (skip on reload: existing moe_kernel already\n'
                '        # binds the permanent CuMemAllocator buffers that layerwise copies into)\n'
                '        if self.moe_kernel is None:\n'
                '            self._build_moe_kernel(layer)',
            ),
        ],
        tag="quantization/mxfp4.py",
    )

    _patch_file(
        vllm_root / "v1/worker/gpu/model_runner.py",
        [
            (
                '        time_before_load = time.perf_counter()\n'
                '        if model is None and load_dummy_weights:\n'
                '            self.load_config.load_format = "dummy"\n'
                '        self.eplb.prepare_load()\n'
                '        eplb_models_added = False\n'
                '        with DeviceMemoryProfiler() as m:',
                '        _weights_pool_factory = kwargs.pop("_weights_pool_factory", None)\n'
                '        from contextlib import ExitStack\n'
                '\n'
                '        _wpool_stack = ExitStack()\n'
                '        if _weights_pool_factory is not None:\n'
                '            _wpool_stack.enter_context(_weights_pool_factory())\n'
                '        try:\n'
                '            return self._load_model_inner(\n'
                '                load_dummy_weights=load_dummy_weights,\n'
                '                model=model,\n'
                '                _weights_pool_factory=_weights_pool_factory,\n'
                '                _wpool_stack=_wpool_stack,\n'
                '            )\n'
                '        finally:\n'
                '            _wpool_stack.close()\n'
                '\n'
                '    def _load_model_inner(\n'
                '        self,\n'
                '        *,\n'
                '        load_dummy_weights: bool = False,\n'
                '        model: nn.Module | None = None,\n'
                '        _weights_pool_factory=None,\n'
                '        _wpool_stack=None,\n'
                '    ) -> None:\n'
                '        time_before_load = time.perf_counter()\n'
                '        if model is None and load_dummy_weights:\n'
                '            self.load_config.load_format = "dummy"\n'
                '        self.eplb.prepare_load()\n'
                '        eplb_models_added = False\n'
                '        with DeviceMemoryProfiler() as m:',
            ),
            (
                '            # Capture warmup providers selected while constructing the model.\n'
                '            with self.jit_warmup_registry.activate():\n'
                '                self.model = model or model_loader.load_model(\n'
                '                    vllm_config=self.vllm_config,\n'
                '                    model_config=self.vllm_config.model_config,\n'
                '                )\n'
                '            log_layer_backends(self.model, self.vllm_config.model_config)',
                '            # Capture warmup providers selected while constructing the model.\n'
                '            from vllm.models.deepseek_v41.nvidia.fitq_moe import (\n'
                '                defer_fitq_pool_load,\n'
                '                finalize_deferred_fitq_loads,\n'
                '            )\n'
                '\n'
                '            with self.jit_warmup_registry.activate(), defer_fitq_pool_load():\n'
                '                self.model = model or model_loader.load_model(\n'
                '                    vllm_config=self.vllm_config,\n'
                '                    model_config=self.vllm_config.model_config,\n'
                '                )\n'
                '            if _weights_pool_factory is not None and _wpool_stack is not None:\n'
                '                # Close and trim target weights MemPool BEFORE materializing\n'
                '                # the 54.61 GiB/rank FITQ pools so ~7 GiB of freed target PWAL\n'
                '                # segments (PyTorch #145168) return to CUDA first.\n'
                '                import gc as _gc\n'
                '                _wpool_stack.close()\n'
                '                _gc.collect()\n'
                '                torch.accelerator.empty_cache()\n'
                '                _wpool_stack.enter_context(_weights_pool_factory())\n'
                '            finalize_deferred_fitq_loads(self.model)\n'
                '            log_layer_backends(self.model, self.vllm_config.model_config)',
            ),
            (
                '            if isinstance(self.speculator, DraftModelSpeculator):\n'
                '                with self.draft_context(), self.jit_warmup_registry.activate():',
                '            if isinstance(self.speculator, DraftModelSpeculator):\n'
                '                if _weights_pool_factory is not None and _wpool_stack is not None:\n'
                '                    # Exit and trim target weights MemPool before draft load\n'
                '                    # so freed target PWAL segments are returned to CUDA.\n'
                '                    import gc as _gc\n'
                '                    _wpool_stack.close()\n'
                '                    _gc.collect()\n'
                '                    torch.accelerator.empty_cache()\n'
                '                    _wpool_stack.enter_context(_weights_pool_factory())\n'
                '                with self.draft_context(), self.jit_warmup_registry.activate():',
            ),
        ],
        tag="v1/worker/gpu/model_runner.py",
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <path-to-site-packages/vllm>")
    vllm_root = Path(sys.argv[1]).resolve()
    if not (vllm_root / "config/engram.py").is_file():
        raise SystemExit(f"Not a valid vllm package root: {vllm_root}")
    patch_dir = Path(__file__).resolve().parent
    print(f"Applying vLLM 0.35.0 DeepSeek-V4.1 SM80 patches to {vllm_root}")
    apply_all(vllm_root, patch_dir)
    print("All patches applied and AST-verified.")


if __name__ == "__main__":
    main()

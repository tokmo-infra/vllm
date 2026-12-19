# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DS4.1-1214: skip unused shards, share the frozen input table within P."""

from pathlib import Path

import torch

from vllm.config import get_current_vllm_config


def load_split_weights(loader, model, model_config, role):
    cfg = get_current_vllm_config()
    parallel = cfg.parallel_config
    draft = type(model).__name__ == "DSparkDeepseekV4ForCausalLM"
    if hasattr(model, "is_unused_checkpoint_weight"):
        raise RuntimeError("checkpoint filter already installed")
    if role == "decode":
        from vllm.distributed import get_dp_group, get_ep_group

        ep = get_ep_group()
        rank = ep.rank_in_group
        count = 8 if draft else 24
        if (
            parallel.tensor_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.data_parallel_size != 16
            or ep.world_size != 16
            or get_dp_group().rank_in_group != rank
            or parallel.enable_eplb
            or parallel.enable_elastic_ep
            or parallel.expert_placement_strategy != "linear"
            or loader.local_expert_ids != set(range(rank * count, (rank + 1) * count))
        ):
            raise RuntimeError(
                "DS1214 decode requires static TP1 DP16 EP16 and linear filtered shards"
            )
    share = role == "prefill" and not draft
    if share:
        _share_input(model, cfg, Path(model_config.model))

    def unused(key: str) -> bool:
        return key.startswith("mtp.") != draft or (share and key == "embed.weight")

    model.is_unused_checkpoint_weight = unused
    try:
        return model.load_weights(
            (key, value)
            for key, value in loader.get_all_weights(model_config, model)
            if not unused(key)
        )
    finally:
        del model.is_unused_checkpoint_weight


def _share_input(model, cfg, root):
    import json

    import torch.distributed as dist
    from safetensors import safe_open

    from vllm.distributed import get_dp_group
    from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage

    group = get_dp_group()
    assert cfg.parallel_config.tensor_parallel_size == 1
    assert group.world_size == cfg.parallel_config.data_parallel_size_local
    emb = model.language_model.model.embed_tokens
    w = emb.weight
    assert w.dtype == torch.bfloat16 and tuple(w.shape) == (129280, 5120)
    assert not w.requires_grad and w.is_contiguous()
    fn = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][
        "embed.weight"
    ]
    assert Path(fn).name == fn
    host, view = DPSharedEngramStorage.share_shm_table(w.nbytes, group)
    cpu = host.view(w.dtype).view_as(w)
    if group.rank_in_group == 0:
        with safe_open(str(root / fn), framework="pt", device="cpu") as f:
            src = f.get_tensor("embed.weight")
            assert src.dtype == w.dtype and src.shape == w.shape
            cpu.copy_(src)
            assert torch.equal(cpu.view(torch.int16), src.view(torch.int16))
    dist.barrier(group=group.cpu_group)
    gpu = view.view(w.dtype).view_as(w)
    for i in range(0, len(w), 2048):
        assert torch.equal(
            cpu[i : i + 2048].view(torch.int16),
            gpu[i : i + 2048].cpu().view(torch.int16),
        )
    emb._shared_input_owner = (host, view)
    w.data = gpu

# SPDX-License-Identifier: Apache-2.0
"""Clean D-only TP1 BF16 projection dispatcher; no diagnostic hooks."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

KEY = "glm53_specialized_tp1_projection"
K, N = 1536, 16384
ROWS = (4, 6, 8, 12)
SCOPE = ContextVar("glm53_sd304", default=None)
DRAFT_METHODS = {"dflash": (5, "fp8", 192), "mtp": (3, "fp8_ds_mla", 128)}


def qualified(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def owner(obj):
    return qualified(type(obj))


def valid_matrix(t, rows, cols, device):
    return (
        tuple(t.shape) == (rows, cols)
        and t.device == device
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.is_contiguous()
        and t.storage_offset() == 0
        and t.data_ptr() % 16 == 0
    )


def configure(manager, model):
    config, device = manager.vllm_config, manager.device
    extra = config.additional_config
    arm = extra.get(KEY) if isinstance(extra, dict) else None
    if arm is None:
        return
    from vllm.config.glm_mla_kv import is_glm_next_nope
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )

    p, s, m, c = (
        config.parallel_config,
        config.speculative_config,
        config.model_config,
        config.compilation_config,
    )
    ep = get_ep_group()
    spec = DRAFT_METHODS.get(getattr(s, "method", None))
    # The CLI pin is validated by config.py. Platform page alignment can grow the
    # scheduler block (64 -> 15104 on B2), but the 64 x 304-byte record ABI stays fixed.
    checks = (
        ("arm", arm in ("reference", "candidate")),
        ("draft_method", spec is not None),
        ("dtype", m.dtype == torch.bfloat16),
        ("glm_nope", is_glm_next_nope(m.hf_text_config)),
        ("enforce_eager", not m.enforce_eager),
        ("lora", config.lora_config is None),
        ("tp_pp", p.tensor_parallel_size == p.pipeline_parallel_size == 1),
        (
            "context_parallel",
            p.decode_context_parallel_size == p.prefill_context_parallel_size == 1,
        ),
        ("expert_parallel", p.enable_expert_parallel),
        ("sequence_parallel_moe", not p.use_sequence_parallel_moe),
        ("ubatching", not p.use_ubatching),
        (
            "dp_ep",
            p.data_parallel_size == p.data_parallel_size_local == ep.world_size == 8,
        ),
        ("target_cache", config.cache_config.cache_dtype == "nvfp4"),
        (
            "block_alignment",
            config.cache_config.user_specified_block_size
            and config.cache_config.block_size % 64 == 0
            and config.cache_config.mamba_block_size == config.cache_config.block_size
            and config.cache_config.mamba_page_size_padded
            == config.cache_config.block_size * 304,
        ),
        ("recoverssm", config.cache_config.use_kda_recoverssm),
        ("prefix_caching", config.cache_config.enable_prefix_caching),
        ("token_budget", config.scheduler_config.max_num_batched_tokens == 1024),
        ("graph_mode", manager.cudagraph_mode.name == "FULL_DECODE_ONLY"),
        ("graph_cap", spec is not None and c.max_cudagraph_capture_size == spec[2]),
        ("draft_tokens", spec is not None and s.num_speculative_tokens == spec[0]),
        ("draft_cache", spec is not None and s.kv_cache_dtype == spec[1]),
        ("sm120", torch.cuda.get_device_capability(device) == (12, 0)),
        ("decode_backend", extra.get("decode_backend", "auto") in ("auto", "stock")),
        ("nope_reuse", extra.get("glm_sm120_reuse_nope_query", "off") == "off"),
    )
    failed = [name for name, ok in checks if not ok]
    if failed:
        raise RuntimeError(
            "TP1 projection: configuration differs from frozen D: "
            + ",".join(failed)
        )
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    if lm.specialized_decode is not None or lm.specialized_decode_config is not None:
        raise RuntimeError("official specialized executor must be inactive")
    aux = list(lm.model.aux_hidden_state_layers)
    if s.method == "dflash" and (not aux or not manager.use_aux_hidden_state_outputs):
        raise RuntimeError("K5 requires stock auxiliary hidden states")
    moe = next(layer.mlp for layer in lm.model._active_layers if layer._mlp_is_moe)
    routed = moe.experts.routed_experts
    pc = routed.moe_config.moe_parallel_config
    weight_method = owner(routed.quant_method)
    if not (
        "nvfp4" in weight_method.lower()
        and routed.w13_weight.dtype == torch.uint8
        and pc.use_ep
        and pc.tp_size == 1
        and pc.ep_size == pc.dp_size == 8
    ):
        raise RuntimeError(f"unexpected loaded NVFP4 EP layout: {weight_method}")
    for layer in lm.model._active_layers:
        if layer.layer_kind != "mla":
            continue
        wrapper = layer.self_attn.mla_attn
        mla, proj = wrapper.mla_attn, wrapper.q_b_proj
        if (
            type(proj) is ColumnParallelLinear
            and proj.tp_size == 1
            and type(proj.quant_method) is UnquantizedLinearMethod
            and proj.bias is None
            and proj.return_bias
            and not getattr(proj, "_use_min_latency_gemm", False)
            and valid_matrix(proj.weight, N, K, device)
            and type(mla.impl) is FlashInferMLASparseSM120Impl
            and mla.kv_cache_dtype == "glm_nvfp4_mla"
            and mla.impl.glm_fp4_ops is not None
        ):
            break
    else:
        raise RuntimeError("NO_COVERAGE: no loaded BF16 TP1 q_b projection on 304B MLA")
    api = mla.impl.glm_fp4_ops.api
    manager._sd304 = {
        "arm": arm,
        "method": s.method,
        "q": spec[0] + 1,
        "ep_rank": ep.rank_in_group,
        "rank": p.data_parallel_rank,
        "wrapper": wrapper,
        "api_module": api,
        "aux_layers": aux,
        "weights": {
            "method": weight_method,
            "ep": pc.ep_size,
            "all2all": pc.all2all_backend,
        },
        "backend": {
            "impl": owner(mla.impl),
            "name": mla.get_attn_backend().get_name(),
            "api": api.__name__,
            "cache": mla.kv_cache_dtype,
            "bytes": 304,
        },
    }
    rows_to_warm = planned_rows(manager, spec[0] + 1)
    if rows_to_warm and arm == "candidate":
        from .glm53_sd_projection import project

        for rows in rows_to_warm:
            project(proj.weight.new_zeros((rows, K)), proj.weight)


def matches_verify(desc, q):
    return (
        desc.cg_mode.name == "FULL"
        and desc.num_ubatches == 1
        and desc.uniform_token_count == q
        and desc.num_tokens in ROWS
        and desc.num_reqs is not None
        and desc.num_tokens == desc.num_reqs * q
    )


def planned_rows(manager, q):
    for mode, descs in manager._capture_descs.items():
        if mode.name == "FULL":
            # The profiling capture uses only a prefix of the manager's plan.
            return sorted(
                {
                    d.num_tokens
                    for d in descs[: manager._max_full_descs_to_capture]
                    if matches_verify(d, q)
                }
            )
    return []


@contextmanager
def capture(manager, desc):
    info = getattr(manager, "_sd304", None)
    if info is None or not matches_verify(desc, info["q"]):
        yield
        return
    route = {"info": info, "rows": desc.num_tokens}
    token = SCOPE.set(route)
    try:
        yield
    finally:
        SCOPE.reset(token)


def projection(wrapper, layer, x):
    run = eligible(wrapper, layer, x)
    if run is None or run["info"]["arm"] == "reference":
        return None
    from .glm53_sd_projection import project

    return project(x, layer.weight)


def eligible(wrapper, layer, x):
    run = SCOPE.get()
    if run is None or run["info"]["wrapper"] is not wrapper:
        return None
    w = layer.weight
    if not torch.cuda.is_current_stream_capturing() or not valid_matrix(
        x, run["rows"], K, w.device
    ):
        return None
    return run

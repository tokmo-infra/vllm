# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone GPU probes extracted from tests/models/glm5next/test_kda_recurrent.py."""
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent_kda
from vllm.models.kimi_k3.nvidia.ops import recoverssm

H, D = 16, 128
LOWER_BOUND = -5.0


def make_inputs(num_seqs: int, query_len: int, device: torch.device):
    """Token-strided q/k/v/beta as the decode path produces them: column
    slices of a merged ``[T, q|k|v]`` conv output and of the fused
    ``[T, qkv|beta|f_a|g_a]`` projection.
    """
    T, proj = num_seqs * query_len, H * D
    qkv = torch.randn(T, 3 * proj, dtype=torch.bfloat16, device=device)
    projected = torch.randn(
        T, 3 * proj + H + 2 * D, dtype=torch.bfloat16, device=device
    )
    q, k, v = (x.view(1, T, H, D) for x in qkv.split(proj, dim=-1))
    beta = projected[:, 3 * proj : 3 * proj + H].unsqueeze(0)
    # (A size-1 token dim gets an arbitrary stride from `view`.)
    assert T == 1 or (q.stride(1) == 3 * proj and beta.stride(1) == projected.stride(0))
    inputs = dict(
        q=q,
        k=k,
        v=v,
        g=torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device),
        beta=beta,
        a_log=0.5 * torch.randn(H, dtype=torch.float32, device=device),
        g_bias=0.1 * torch.randn(H * D, dtype=torch.float32, device=device),
        cu_seqlens=torch.arange(0, T + 1, query_len, dtype=torch.int32, device=device),
    )
    # Slot 0 is NULL_BLOCK_ID; sequences own random distinct slots (one per
    # token in the spec-decode layout).
    slots = torch.randperm(T, device=device).to(torch.int32) + 1
    if query_len == 1:
        inputs["ssm_state_indices"] = slots
    else:
        inputs["ssm_state_indices"] = slots.view(num_seqs, query_len)
        inputs["num_accepted_tokens"] = torch.randint(
            1, query_len + 1, (num_seqs,), dtype=torch.int32, device=device
        )
    state = torch.randn(T + 1, H, D, D, dtype=torch.float32, device=device)
    return inputs, state


def run_kernel(inputs: dict, state: torch.Tensor) -> torch.Tensor:
    out, _ = fused_recurrent_kda(
        **inputs,
        initial_state=state,
        use_qk_l2norm_in_kernel=True,
        sigmoid_beta=True,
        compute_gate=True,
        lower_bound=LOWER_BOUND,
    )
    return out


def test_glm_recoverssm_matches_candidate_states_across_align_boundary():
    """GLM's candidate states are the oracle for accepted and boundary states."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
        KDARecoverSSMCommitContext,
        kda_recoverssm_verify,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_seqs, query_len, block_size = 3, 3, 8

    def indices(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    inputs, initial_state = make_inputs(num_seqs, query_len, device)
    initial_state.mul_(0.1)
    candidate_indices = inputs["ssm_state_indices"]
    inputs["num_accepted_tokens"].fill_(1)
    candidate_states = initial_state.clone()
    ref_output = run_kernel(inputs, candidate_states)

    # The 3-token verify starting at position 6 reads the running state
    # pre-copied to the next column. Accept 1/2/3 tokens: before/on/after B.
    running = indices([4, 5, 6])
    request_rows = indices([0, 2, 3])  # Row 1 is a non-verify prefill.
    block_table = indices([[1, 4], [0, 0], [2, 5], [3, 6]])
    checkpoint = initial_state[:7].clone()
    checkpoint[running] = initial_state[candidate_indices[:, 0]]
    before_verify = checkpoint.clone()

    history_len = 3
    conv = torch.randn(
        7,
        history_len + query_len - 1,
        3 * H * D,
        dtype=torch.bfloat16,
        device=device,
    )
    conv_before_commit = conv.clone()
    conv_page = conv.transpose(1, 2).contiguous() if is_conv_state_dim_first() else conv
    correction = torch.empty(7, H, query_len, D, dtype=torch.float32, device=device)
    key_gate = torch.empty(7, H, query_len, 2 * D, dtype=torch.bfloat16, device=device)
    layer = SimpleNamespace(
        kv_cache=(conv_page, checkpoint, correction, key_gate),
        A_log=inputs["a_log"].view(1, 1, H, 1),
        dt_bias=inputs["g_bias"],
        local_num_heads=H,
        head_dim=D,
        gate_lower_bound=LOWER_BOUND,
    )
    output = kda_recoverssm_verify(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        raw_g=inputs["g"],
        raw_beta=inputs["beta"],
        A_log=layer.A_log.view(H),
        dt_bias=layer.dt_bias,
        lower_bound=layer.gate_lower_bound,
        checkpoint_state=checkpoint,
        correction_cache=correction,
        kg_cache=key_gate,
        query_start_loc=inputs["cu_seqlens"],
        state_indices=running,
        spec_query_len=query_len,
    )
    torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(checkpoint, before_verify, rtol=0, atol=0)

    ctx = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=query_len, max_num_reqs=4
    )
    ctx.commit(
        indices([1, 0, 2, 3]),
        running,
        inputs["cu_seqlens"],
        request_indices=request_rows,
        block_table=block_table,
        num_computed_tokens=indices([6, 0, 6, 6]),
        mamba_block_size=block_size,
    )
    # Row 2 takes both a checkpoint at B (two tokens) and a running state at B+1.
    writes = [(0, 1, 1), (1, 2, 2), (2, 3, 2), (2, 6, 3)]
    conv_actual = conv_page.transpose(1, 2) if is_conv_state_dim_first() else conv_page
    for row, block, accepted in writes:
        expected_state = candidate_states[candidate_indices[row, accepted - 1]]
        torch.testing.assert_close(
            checkpoint[block], expected_state, rtol=3e-3, atol=3e-3
        )
        expected_history = conv_before_commit[4 + row, accepted - 1 : accepted + 2]
        torch.testing.assert_close(conv_actual[block, :history_len], expected_history)
    untouched = indices([0, 4, 5])
    torch.testing.assert_close(
        checkpoint[untouched], before_verify[untouched], rtol=0, atol=0
    )
    torch.testing.assert_close(conv_actual[untouched], conv_before_commit[untouched])


def test_glm_recoverssm_full_replay_swapped_slots_and_late_block():
    """Replay one GLM KDA graph twice, committing actual MRv2 metadata outside it."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateCopyFuncCalculator,
        is_conv_state_dim_first,
    )
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAAttentionBackend
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MambaSpec
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    from vllm.v1.worker.utils import AttentionGroup

    torch.manual_seed(1)
    device = torch.device("cuda", torch.cuda.current_device())
    num_slots, num_pages, width, block_size, history = 4, 7, 3, 8, 3
    num_tokens, channels = 2 * width, 3 * H * D
    dim_first = is_conv_state_dim_first()

    def i32(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    def history_view(conv):
        return conv.transpose(1, 2) if dim_first else conv

    conv = torch.randn(
        num_pages,
        (channels if dim_first else history + width - 1),
        (history + width - 1 if dim_first else channels),
        device=device,
        dtype=torch.bfloat16,
    )
    recurrent = torch.randn(num_pages, H, D, D, device=device) * 0.1
    correction = torch.empty(num_pages, H, width, D, device=device)
    key_gate = torch.empty(
        num_pages, H, width, 2 * D, device=device, dtype=torch.bfloat16
    )
    caches = (conv, recurrent, correction, key_gate)
    layer = SimpleNamespace(
        kv_cache=caches,
        prefix="kda",
        num_spec=width - 1,
        local_num_heads=H,
        head_dim=D,
        local_projection_size=H * D,
        _conv_state_dim_first=dim_first,
        _merged_conv_weight=torch.randn(
            channels, history + 1, device=device, dtype=torch.bfloat16
        ),
        q_conv1d=SimpleNamespace(bias=None),
        kda_safe_gate=True,
        gate_lower_bound=LOWER_BOUND,
        kda_lower_bound=LOWER_BOUND,
        A_log=torch.randn(1, 1, H, 1, device=device) * 0.2,
        dt_bias=torch.randn(H * D, device=device) * 0.1,
    )
    spec = MambaSpec(
        block_size=block_size,
        shapes=tuple(t.shape[1:] for t in caches),
        dtypes=tuple(t.dtype for t in caches),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
    )
    cache_config = KVCacheConfig(
        num_pages, [], [KVCacheGroupSpec([layer.prefix], spec)]
    )
    mode = CUDAGraphMode.FULL_DECODE_ONLY
    config = SimpleNamespace(
        num_speculative_tokens=width - 1,
        num_new_sampled_tokens_per_step=1,
        use_v2_model_runner=True,
        additional_config={"gdn_prefill_backend": "triton"},
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(),
            max_model_len=2 * block_size,
            get_inputs_embeds_size=lambda: H * D,
            dtype=torch.bfloat16,
            enable_prompt_embeds=False,
            uses_mrope=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=width - 1, parallel_drafting=False
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=num_slots, max_num_batched_tokens=num_tokens
        ),
        cache_config=SimpleNamespace(mamba_cache_mode="align", use_kda_recoverssm=True),
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            max_cudagraph_capture_size=num_tokens,
            static_forward_context={layer.prefix: layer},
        ),
    )
    backend = KimiK3KDAAttentionBackend
    builder = backend.get_builder_cls()(spec, [layer.prefix], config, device)
    groups = [
        [AttentionGroup(backend, [layer.prefix], spec, 0, metadata_builders=[builder])]
    ]
    tables = BlockTables([block_size], num_slots, num_tokens, [2], device)
    buffers = InputBuffers(num_slots, num_tokens, device)
    model = SimpleNamespace(
        get_mamba_state_copy_funcs=lambda types: {
            kind: MambaStateCopyFuncCalculator.kda_state_copy_func() for kind in types
        },
    )
    state = MambaHybridModelState(config, model, None, device)
    state._mamba_state_idx_gpu.copy_(i32([-1, 0, -1, 0]))
    state.initialize_kv_cache(cache_config, tables)

    qkv = torch.empty(num_tokens, channels, device=device, dtype=torch.bfloat16)
    gate = torch.empty(1, num_tokens, H, D, device=device, dtype=torch.bfloat16)
    beta = torch.empty(1, num_tokens, H, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(gate)
    args = (qkv, gate, beta)

    def forward(layer, metadata, args, out):
        context = ForwardContext({}, metadata, {})
        with override_forward_context(context):
            Glm5NextLinearAttention._forward(layer, *args, out)

    def prepare(batch, block_tables, *, capture=False):
        return state.prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            block_tables,
            tables.slot_mappings,
            groups,
            cache_config,
            for_capture=capture,
        )

    dummy = InputBatch.make_dummy(2, num_tokens, buffers, max_query_len=width)
    capture_meta = prepare(dummy, tables.get_dummy_block_tables(2), capture=True)
    for x in args:
        x.zero_()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(layer, capture_meta, args, out)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        forward(layer, capture_meta, args, out)

    expected_ssm, expected_conv = recurrent.clone(), history_view(conv).clone()
    history_by_page = history_view(conv)
    computed = i32([0, 2, 0, 5])
    tables.append_block_ids(3, ([1],), overwrite=True)
    tables.append_block_ids(1, ([2],), overwrite=True)
    for step, (slots, lens, sampled, src, writes, columns) in enumerate(
        [
            ([3, 1], [2, 3], [2, 1], [1, 2], [(0, 1, 2), (1, 2, 1)], [-1, 0, -1, 0]),
            (
                [1, 3],
                [3, 2],
                [2, 2],
                [2, 1],
                [(0, 2, 2), (1, 1, 1), (1, 4, 2)],
                [-1, 0, -1, 1],
            ),
        ]
    ):
        if step == 1:
            tables.append_block_ids(3, ([4],), overwrite=False)
        tables.apply_staged_writes()
        mapping = i32(slots).long()
        block_tables = tables.gather_block_tables(mapping, num_reqs_padded=2)
        offsets = np.array([0, lens[0], sum(lens)], dtype=np.int32)
        batch = replace(
            dummy,
            idx_mapping=mapping,
            num_tokens=sum(lens),
            num_scheduled_tokens=np.array(lens),
            num_draft_tokens_per_req=np.array(lens) - 1,
            query_start_loc=i32(offsets),
            query_start_loc_np=offsets,
            seq_lens=computed[mapping] + i32(lens),
            seq_lens_cpu_upper_bound=(computed[mapping] + i32(lens)).cpu(),
        )
        state.preprocess_state(batch, block_tables, cache_config, computed)
        meta = prepare(batch, block_tables)
        for x in args:
            x.normal_()

        # Original GLM verify writes one recurrent candidate per input token.
        # Its conv rolling window gives the history for each accepted prefix.
        candidates = i32([[1, 2, 3], [4, 5, 6]])
        ref_ssm, ref_conv = torch.empty_like(recurrent), torch.zeros_like(conv)
        ref_history = history_view(ref_conv)
        ref_ssm[candidates[:, 0]] = expected_ssm[src]
        ref_history[candidates[:, 0], :history] = expected_conv[src, :history]
        ref_layer = SimpleNamespace(**{**vars(layer), "kv_cache": (ref_conv, ref_ssm)})
        ref_meta = replace(meta[layer.prefix], spec_state_indices_tensor=candidates)
        ref_out = torch.empty_like(out)
        forward(
            ref_layer, {layer.prefix: ref_meta}, tuple(x.clone() for x in args), ref_out
        )

        graph.replay()
        torch.testing.assert_close(
            out[:, : sum(lens)], ref_out[:, : sum(lens)], rtol=1e-2, atol=1e-3
        )
        num_sampled = i32(sampled)
        computed.index_add_(0, mapping, num_sampled)
        state.postprocess_state(mapping, num_sampled, computed)
        assert state._mamba_state_idx_gpu.tolist() == columns
        assert state.num_accepted_tokens_gpu.tolist() == [1] * num_slots
        for row, block, accepted in writes:
            expected_ssm[block] = ref_ssm[candidates[row, accepted - 1]]
            expected_conv[block, :history] = ref_history[
                candidates[row, 0], accepted - 1 : accepted - 1 + history
            ]
            torch.testing.assert_close(
                recurrent[block], expected_ssm[block], rtol=3e-3, atol=3e-3
            )
            torch.testing.assert_close(
                history_by_page[block, :history], expected_conv[block, :history]
            )


if __name__ == "__main__":
    role = sys.argv[1]
    site = "/usr/local/lib/python3.12/dist-packages" if role == "p" else "/opt/glm-r6/d"
    assert str(Path(recoverssm.__file__)).startswith(site + "/vllm/")
    assert hashlib.sha256(Path("/usr/local/bin/vllm-rs").read_bytes()).hexdigest() == (
        "0f4f79cfde3d57dd5319a69724a4d07622c9b1636e35b676bdf216e896f7a709"
    )
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (12, 0)
    with torch.inference_mode():
        test_glm_recoverssm_matches_candidate_states_across_align_boundary()
        torch.cuda.synchronize()
        print("GPU_CASE_OK KDA boundary/checkpoint state", flush=True)
        test_glm_recoverssm_full_replay_swapped_slots_and_late_block()
        torch.cuda.synchronize()
        print("GPU_CASE_OK KDA CUDA graph replay/swapped slots", flush=True)
    print("GPU_OK", role, torch.cuda.get_device_name(), flush=True)

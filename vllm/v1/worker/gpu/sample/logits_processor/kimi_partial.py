# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in byte-prefix constraint for K31 terminal-space healing."""

from pathlib import Path
from typing import TYPE_CHECKING

from cachetools import LRUCache

from vllm.tokenizers.kimi_partial import (
    K31_PARTIAL_HEALING_KEY,
    build_partial_prefix_mask,
)
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )


def mask_space_replay(
    logits: "torch.Tensor",
    first_rows: "torch.Tensor",
    allowed: "torch.Tensor",
) -> "torch.Tensor":
    # Keep existing masks (grammar, bad words, allowed_token_ids) intact.
    return logits.masked_fill_(first_rows[:, None] & ~allowed[None, :], -float("inf"))


def mask_partial_prefix(
    logits,
    ctx,
    prompt_lens,
    total_lens,
    history,
    byte_lengths,
    packed,
    mask_bases,
    prefix_sizes,
    history_size,
):
    """Derive replay progress from committed IDs and this row's draft prefix.

    No mutable call counter or CPU copy of sampled IDs is used. A rejected draft
    never advances the next call, and resumption reads the committed history.
    Rows within each request follow sequence order, as in InputBatch.
    """
    import torch

    slots = ctx.expanded_idx_mapping.long()
    prompt_len = prompt_lens[slots]
    total_len = total_lens[slots]
    prefix_size = prefix_sizes[slots]
    output_count = ctx.pos - prompt_len + 1
    active = (output_count >= 0) & (output_count < prefix_size)
    indices = torch.arange(history_size, device=logits.device)
    committed = torch.minimum(total_len - prompt_len, output_count).clamp(
        0, history_size
    )
    valid = (indices[None, :] < committed[:, None]) & active[:, None]
    positions = (prompt_len[:, None] + indices[None, :]).clamp(max=history.shape[1] - 1)
    ids = torch.where(valid, history[slots[:, None], positions.long()], 0)
    sizes = torch.where(valid, byte_lengths[ids.long()], 0)
    offsets = sizes.sum(1)
    draft_rows = ctx.pos >= total_len
    draft_sizes = torch.where(draft_rows, byte_lengths[ctx.input_ids.long()], 0)
    cumulative = torch.cat((draft_sizes.new_zeros(1), draft_sizes.cumsum(0)))
    starts = (
        torch.arange(logits.shape[0], device=logits.device) - ctx.expanded_local_pos
    )
    offsets += cumulative[1:] - cumulative[starts.long()]
    offsets = torch.minimum(offsets, prefix_size).long()
    mask_rows = torch.where(active, mask_bases[slots] + offsets, 0)
    if logits.is_cuda:
        from xgrammar import apply_token_bitmask_inplace

        # Use the existing packed-mask kernel instead of materializing several
        # batch-by-vocabulary intermediates on the GPU.
        apply_token_bitmask_inplace(logits, packed[mask_rows])
        return logits
    tokens = torch.arange(logits.shape[1], device=logits.device)
    allowed = (
        (packed[mask_rows[:, None], tokens[None, :] // 32] >> (tokens[None, :] % 32))
        & 1
    ).bool()
    return logits.masked_fill_(~allowed, -float("inf"))


class KimiPartialSpaceLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: "LogitsProcRequestState"):
        import numpy as np
        import torch
        from tiktoken.load import load_tiktoken_bpe

        model = vllm_config.model_config
        if model.hf_config.model_type != "kimi_k31":
            raise ValueError("K31 partial healing requires a kimi_k31 model")
        # This deployment uses the native, local checkpoint vocabulary. Fail at
        # startup rather than enabling prompt rewind without a matching mask.
        self.vocab = load_tiktoken_bpe(str(Path(model.tokenizer) / "tiktoken.model"))
        ids = list(self.vocab.values())
        if not ids or min(ids) < 0 or max(ids) >= req_states.vocab_size:
            raise ValueError("K31 partial healing vocabulary does not match the model")
        self.words = sorted(self.vocab)
        self.req_states = req_states
        self.byte_lengths = torch.zeros(
            req_states.vocab_size, dtype=torch.int32, device=req_states.device
        )
        self.byte_lengths[ids] = torch.tensor(
            [len(word) for word in self.vocab],
            dtype=torch.int32,
            device=req_states.device,
        )
        self.masks = [None] * req_states.max_num_reqs
        self.mask_cache: LRUCache[tuple[str, tuple[int, ...] | None], torch.Tensor] = (
            LRUCache(maxsize=16)
        )
        self.prefix_sizes_np = np.zeros(req_states.max_num_reqs, dtype=np.int64)
        self._masks_dirty = True

    @classmethod
    def validate_params(cls, sampling_params: "SamplingParams") -> None:
        prefix = (sampling_params.extra_args or {}).get(K31_PARTIAL_HEALING_KEY)
        if prefix is not None and not isinstance(prefix, str):
            raise ValueError("K31 partial healing requires a replay string")
        if prefix and (
            sampling_params.structured_outputs is not None
            or sampling_params.thinking_token_budget is not None
            or not sampling_params.detokenize
            or sampling_params.bad_words
        ):
            raise ValueError(
                "K31 partial healing requires text decoding without "
                "structured outputs, bad_words or a thinking token budget"
            )

    def _mask(self, prefix: str, allowed: tuple[int, ...] | None):
        import torch

        key = (prefix, allowed)
        cached = self.mask_cache.get(key)
        if cached is not None:
            return cached
        packed = build_partial_prefix_mask(
            self.vocab,
            prefix.encode("utf-8"),
            self.req_states.vocab_size,
            allowed,
            words=self.words,
        )
        result = torch.from_numpy(packed.view("int32")).to(self.req_states.device)
        self.mask_cache[key] = result
        return result

    def add_request(self, req_idx: int, sampling_params: "SamplingParams") -> bool:
        self.validate_params(sampling_params)
        prefix = (sampling_params.extra_args or {}).get(K31_PARTIAL_HEALING_KEY)
        # Slot reuse must clear the previous request's constraint.
        allowed = sampling_params.allowed_token_ids
        mask = (
            self._mask(prefix, tuple(sorted(allowed)) if allowed is not None else None)
            if prefix
            else None
        )
        self._masks_dirty |= self.masks[req_idx] is not mask
        self.masks[req_idx] = mask
        self.prefix_sizes_np[req_idx] = len(prefix.encode()) if prefix else 0
        return bool(prefix)

    def apply_staged_writes(self) -> None:
        if not self._masks_dirty:
            return
        import torch

        device = self.req_states.device
        tables = [
            torch.full(
                (1, (self.req_states.vocab_size + 31) // 32),
                -1,
                dtype=torch.int32,
                device=device,
            )
        ]
        bases = [0] * len(self.masks)
        seen: dict[int, int] = {}
        offset = 1
        for slot, mask in enumerate(self.masks):
            if mask is not None:
                if id(mask) not in seen:
                    seen[id(mask)] = offset
                    offset += mask.shape[0]
                    tables.append(mask)
                bases[slot] = seen[id(mask)]
        self.packed = torch.cat(tables)
        self.mask_bases = torch.tensor(bases, dtype=torch.int64, device=device)
        self.prefix_sizes = torch.tensor(self.prefix_sizes_np, device=device)
        self._masks_dirty = False

    def apply(self, logits: "torch.Tensor", ctx: "LogitsContext") -> "torch.Tensor":
        # Async P/D can count rejected draft slots in the host length bound.
        # Only the current GPU row position can prove replay is complete.
        sizes = self.prefix_sizes_np[ctx.idx_mapping_np]
        history_size = int(sizes.max(initial=0))
        if history_size == 0:
            return logits
        return mask_partial_prefix(
            logits,
            ctx,
            self.req_states.prompt_len.gpu,
            self.req_states.total_len.gpu,
            self.req_states.all_token_ids.gpu,
            self.byte_lengths,
            self.packed,
            self.mask_bases,
            self.prefix_sizes,
            history_size,
        )

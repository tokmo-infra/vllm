# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless token-boundary repair for K31 prefixes ending in ASCII space."""

from typing import Any

K31_PARTIAL_HEALING_KEY = "k31_partial_space_healing"
K31_PARTIAL_HEALING_PROCESSOR = (
    "vllm.v1.worker.gpu.sample.logits_processor.kimi_partial:"
    "KimiPartialSpaceLogitsProcessor"
)


def partial_space_healing_enabled(processors: list[Any] | None) -> bool:
    for processor in processors or ():
        name = (
            processor
            if isinstance(processor, str)
            else f"{processor.__module__}:{processor.__qualname__}"
        )
        if name == K31_PARTIAL_HEALING_PROCESSOR:
            return True
    return False


def needs_partial_space_healing(content: Any) -> bool:
    return isinstance(content, str) and content.endswith(" ")


# Each extra byte costs one packed vocabulary mask. Extremely long tails
# retain the original prompt, without allocating a replay table.
MAX_PARTIAL_REPLAY_BYTES = 512


def split_partial_space_prefix(tokenizer, content: str) -> tuple[list[int], str]:
    """Rewind the terminal whitespace run to a whole native token boundary."""
    original = tokenizer._encode_text_piece(content, allow_special_tokens=False)
    if not needs_partial_space_healing(content):
        return original, ""

    # Spaces can merge with tabs and newlines further back than the final
    # token. Measure the run without stripping any bytes from the response.
    size = len(content) - len(content.rstrip())
    if size > MAX_PARTIAL_REPLAY_BYTES:
        return original, ""
    suffix = content[-size:].encode("utf-8")
    pending = b""
    for index in range(len(original) - 1, -1, -1):
        pending = tokenizer.model.decode_single_token_bytes(original[index]) + pending
        if len(pending) > MAX_PARTIAL_REPLAY_BYTES:
            return original, ""
        # A native token can start inside a multi-byte character.
        if len(pending) < len(suffix) or pending[0] & 0xC0 == 0x80:
            continue
        replay = pending.decode("utf-8")
        if not pending.endswith(suffix) or not content.endswith(replay):
            break
        return original[:index], replay
    raise ValueError("K31 partial tokenizer did not preserve the original bytes")


def build_partial_prefix_mask(
    vocab, prefix: bytes, vocab_size: int, allowed=None, *, words=None
):
    """Packed masks for every byte offset, including multi-token replay.

    Prune paths that cannot finish the prefix under allowed_token_ids so an
    apparently valid first token cannot strand the sampler at a later offset.
    """
    from bisect import bisect_left

    import numpy as np

    words = sorted(vocab) if words is None else words
    permitted = set(allowed) if allowed is not None else None
    masks = np.zeros((len(prefix) + 1, (vocab_size + 31) // 32), dtype=np.uint32)
    masks[-1, :] = np.uint32(0xFFFFFFFF)
    reachable = [False] * len(prefix) + [True]
    for offset in range(len(prefix) - 1, -1, -1):
        remaining = prefix[offset:]
        candidates = []
        start = bisect_left(words, remaining)
        for index in range(start, len(words)):
            word = words[index]
            if not word.startswith(remaining):
                break
            candidates.append((vocab[word], len(word)))
        for size in range(1, len(remaining)):
            token_id = vocab.get(remaining[:size])
            if token_id is not None:
                candidates.append((token_id, size))
        ids = [
            token_id
            for token_id, size in candidates
            if (permitted is None or token_id in permitted)
            and reachable[min(len(prefix), offset + size)]
        ]
        if ids:
            indices = np.asarray(ids, dtype=np.int64)
            np.bitwise_or.at(
                masks[offset],
                indices // 32,
                np.left_shift(np.uint32(1), (indices % 32).astype(np.uint32)),
            )
            reachable[offset] = True
    if not reachable[0]:
        raise ValueError("allowed_token_ids cannot complete the partial prefix")
    return masks


class PartialSpaceReplayError(ValueError):
    """A request's sampled prefix does not match its replay constraint."""


class PartialSpaceReplay:
    """Remove only replayed input, across chunks and before stop matching."""

    def __init__(self, prefix: str = " ") -> None:
        self.pending = prefix

    def consume(self, text: str) -> str:
        # Incremental UTF-8 decoding can initially produce no text.
        if not self.pending or not text:
            return text
        consumed = min(len(text), len(self.pending))
        if text[:consumed] != self.pending[:consumed]:
            raise PartialSpaceReplayError(
                "K31 partial space replay did not preserve the prefix"
            )
        self.pending = self.pending[consumed:]
        return text[consumed:]

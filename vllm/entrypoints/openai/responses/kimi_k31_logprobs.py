# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select sampled logprobs for parsed K31 response text, preserving token IDs."""

from collections.abc import Sequence

from vllm.logprobs import LogprobsOnePosition, SampleLogprobs
from vllm.tokenizers import TokenizerLike
from vllm.v1.token_buffer import rfind_token_sequences


class KimiK31OutputLogprobs:
    def __init__(
        self, tokenizer: TokenizerLike, prompt_token_ids: Sequence[int] = ()
    ) -> None:
        self.tokenizer = tokenizer
        self.markers = {
            tuple(tokenizer.encode(marker, add_special_tokens=False)): in_response
            for marker, in_response in (
                ("<|open|>think<|sep|>", False),
                ("<|close|>think<|sep|>", True),
                ("<|open|>response<|sep|>", True),
                ("<|close|>response<|sep|>", False),
                ("<|open|>tools<|sep|>", False),
                ("<|close|>message<|sep|>", False),
                ("<|end_of_msg|>", False),
            )
        }
        markers = list(self.markers)
        last_marker = rfind_token_sequences(prompt_token_ids, markers)[1]
        self.in_response = (
            self.markers[markers[last_marker]] if last_marker >= 0 else False
        )
        self.prefixes = {
            marker[:length] for marker in markers for length in range(1, len(marker))
        }
        self.header: list[tuple[int, LogprobsOnePosition]] = []
        self.pending: list[tuple[int, LogprobsOnePosition]] = []
        self.text = ""

    def append(self, token_ids: Sequence[int], logprobs: SampleLogprobs) -> None:
        if len(token_ids) != len(logprobs):
            raise ValueError("K31 token IDs and logprobs must have equal lengths")
        for index, token_id in enumerate(token_ids):
            row = logprobs[index]
            self.header.append((token_id, row))
            while self.header:
                ids = tuple(token_id for token_id, _ in self.header)
                if ids in self.markers:
                    self.in_response = self.markers[ids]
                    self.header.clear()
                    break
                if ids in self.prefixes:
                    break
                token = self.header.pop(0)
                if self.in_response:
                    self.pending.append(token)

    def take(self, content: str) -> tuple[list[int], list[LogprobsOnePosition]]:
        """Release only whole sampled tokens already exposed by the text parser.

        The parser and detokenizer can hold partial markers or UTF-8 sequences
        across chunks. Keep their probability rows until the text is emitted;
        encoding the parsed text again would lose the sampled segmentation.
        """
        self.text += content
        candidates = self.pending + (self.header if self.in_response else [])
        ids = [token_id for token_id, _ in candidates]

        def decode(count: int) -> str:
            return self.tokenizer.decode(ids[:count], skip_special_tokens=False)

        count = len(ids)
        decoded = decode(count)
        if decoded != self.text:
            # Usually a whole delta matches. Only buffered boundaries need a
            # prefix search, over unconsumed tokens rather than the full output.
            count = 0
            decoded = ""
            for end in range(1, len(ids) + 1):
                prefix = decode(end)
                if prefix and self.text.startswith(prefix):
                    count, decoded = end, prefix
        selected = candidates[:count]
        from_header = max(0, count - len(self.pending))
        del self.pending[:count]
        del self.header[:from_header]
        self.text = self.text[len(decoded) :]
        return [token_id for token_id, _ in selected], [row for _, row in selected]

    def finish(self) -> None:
        if self.text:
            raise ValueError("K31 output_text logprobs do not align with parsed text")

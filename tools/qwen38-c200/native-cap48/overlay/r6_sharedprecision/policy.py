# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Static FULL graph selection and the existing CPU DP vote encoding."""

CAPACITY = 48  # Maximum local rows in the allocated transport workspace.
MAX_LAYERS = 48
ALLOW_DRAFT_SKIP = 1
NATIVE_OK = 2
NATIVE_REAL = 4


def parse_selection(layer_text, bucket_text, width):
    def integers(text):
        fields = text.split(",")
        if any(not x.isascii() or not x.isdecimal() for x in fields):
            raise ValueError("Expected a comma-separated list of decimal integers")
        result = tuple(sorted(map(int, fields)))
        if len(result) != len(set(result)):
            raise ValueError("Duplicate native layer or bucket")
        return result

    layers = tuple(range(MAX_LAYERS)) if layer_text == "all" else integers(layer_text)
    buckets = () if bucket_text == "auto" else integers(bucket_text)
    if len(layers) > MAX_LAYERS or layers[-1] >= 48:
        raise ValueError("Select 1–48 distinct main layers in [0, 47]")
    if not 2 <= width <= CAPACITY or any(
        not 0 < n <= CAPACITY or n % width for n in buckets
    ):
        raise ValueError("Buckets must fit the workspace and contain full verify rows")
    return layers, buckets


def graph_key(desc):
    return (
        desc.cg_mode.name,
        desc.num_tokens,
        desc.num_reqs,
        desc.uniform_token_count,
        desc.max_query_len,
        desc.num_ubatches,
        desc.num_active_loras,
    )


def is_candidate(desc, buckets, width):
    rows = desc.num_tokens
    return (
        width > 1
        and 0 < rows <= CAPACITY
        and rows % width == 0
        and (not buckets or rows in buckets)
        and graph_key(desc)
        == (
            "FULL",
            rows,
            rows // width,
            width,
            None,
            1,
            0,
        )
    )


def local_vote(
    state, requests, *, dummy, profile, rows, width, expected_width, max_bucket
):
    if profile or width != expected_width or not 0 < rows <= max_bucket:
        return 0
    if dummy:
        return NATIVE_OK
    if state is None or state.has_prefill:
        return 0
    if any(k.startswith(("_warmup", "_v2_mixed_warmup")) for k in requests):
        return 0
    drafts = state.num_draft_tokens_np
    if (
        drafts is not None
        and len(drafts) == len(requests)
        and rows == width * len(drafts)
        and (drafts == width - 1).all()
    ):
        return NATIVE_OK | NATIVE_REAL
    return 0


def decode_vote(columns):
    """Return (stock skip-drafts agreement, at least one real/all eligible)."""
    return (
        all(v & ALLOW_DRAFT_SKIP for v in columns),
        all(v & NATIVE_OK for v in columns) and any(v & NATIVE_REAL for v in columns),
    )

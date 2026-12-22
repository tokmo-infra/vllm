# SPDX-License-Identifier: Apache-2.0
"""Replay a 140032-token prefix and independently drop every required tail page."""

from types import SimpleNamespace as S
from collections import namedtuple
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator as C,
    ExternalCachedBlockPool as Pool,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager as F,
    MambaManager as M,
    DFlashSlidingWindowManager as D,
)


class Group(namedtuple("Group0", "manager_config block_size group_ids")):
    @property
    def manager_cls(self):
        return self.manager_config.manager_cls


c = C.__new__(C)
c.hash_block_size = 256
c.lcm_block_size = 8192
c.enable_partial_hash_hits = True
c.kv_cache_groups = [None] * 5
c.attention_groups = [
    Group(S(manager_cls=F), 8192, [3]),
    Group(S(manager_cls=M), 8192, [0, 1, 2]),
    Group(S(manager_cls=D, params=D.Params(sliding_window=2048)), 256, [4]),
]
H = [i.to_bytes(32, "big") for i in range(1, 600)]
L = 140032
end = 139776
pages = (
    [(g, n) for g in range(3) for n in (139264, end)]
    + [(3, n) for n in range(8192, 139265, 8192)]
    + [(3, end)]
    + [(4, n) for n in range(138240, L + 1, 256)]
)


def query(req, remove=None):
    known = {(g, H[n // 256 - 1]) for g, n in pages if (g, n) != remove}
    return c.find_longest_cache_hit(H, L, Pool(256, known), request_end=req)


def test_shorter_hit_keeps_target_window():
    mask, hit = query(L)
    assert query(None)[1] == 0
    assert hit == end
    assert c.load_mask(H, hit, request_end=L) == mask
    required = (
        [(g, end) for g in range(4)]
        + [(3, 8192), (3, 139264)]
        + [(4, n) for n in range(138240, end + 1, 256)]
    )
    for page in required:
        assert query(L, page)[1] < end, page
    assert query(L, (4, L))[1] == end
    assert query(L - 256)[1] == 0


if __name__ == "__main__":
    test_shorter_hit_keeps_target_window()

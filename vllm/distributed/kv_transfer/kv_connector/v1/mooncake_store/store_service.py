# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from collections.abc import Callable
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)


if hasattr(queue, "ShutDown"):
    StoreQueue = queue.Queue
    StoreQueueClosed = queue.ShutDown
else:

    class StoreQueueClosed(Exception):
        pass

    class StoreQueue(queue.Queue):
        """Gracefully close the Store's unbounded, blocking queues on 3.11/3.12."""

        _closed = False

        def _put(self, item):
            # Queue.put already holds the queue mutex here. No extra lock.
            if self._closed:
                raise StoreQueueClosed
            super()._put(item)

        def get(self, block=True, timeout=None):
            with self.not_empty:
                if not self._qsize():
                    if self._closed:
                        raise StoreQueueClosed
                    if not block:
                        raise queue.Empty
                    if timeout is not None and timeout < 0:
                        raise ValueError("'timeout' must be non-negative")
                    if not self.not_empty.wait_for(
                        lambda: self._closed or self._qsize(), timeout
                    ):
                        raise queue.Empty
                    if not self._qsize():
                        raise StoreQueueClosed
                item = self._get()
                self.not_full.notify()
                return item

        def shutdown(self):
            with self.not_empty:
                self._closed = True
                self.not_empty.notify_all()


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta] = StoreQueue()
        self.load_queue: queue.Queue[ReqMeta] = StoreQueue()

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        results = self.store.batch_put_from_multi_buffers(
            keys, addrs, sizes, replicate_config
        )
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results

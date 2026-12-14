# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in P-only extension of the C300 scheduler. No change to GPU workers."""

import os
import uuid
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .control import Endpoint
from .policy import PolicyLoader


class LabScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pc = self.parallel_config
        kv = self.vllm_config.kv_transfer_config
        if kv is None:
            raise ValueError("missing P connector")
        if kv.kv_connector == "MultiConnector":
            roles = [
                c.get("kv_role")
                for c in kv.kv_connector_extra_config["connectors"]
                if c.get("kv_connector") == "MooncakeConnector"
            ]
        else:
            roles = [kv.kv_role] if kv.kv_connector == "MooncakeConnector" else []
        if (
            roles != ["kv_producer"]
            or not self.scheduler_config.async_scheduling
            or not self.scheduler_config.enable_chunked_prefill
            or pc.pipeline_parallel_size != 1
        ):
            raise ValueError("lab needs an async PP1 Mooncake producer")
        self._lab_id = uuid.uuid4().hex
        self._store_slot = None
        if pc.data_parallel_size_local != pc.data_parallel_size:
            if (
                os.getenv("GLM_LAB_WIDE") != "1"
                or os.getenv("GLM_LAB_RESIDENT") != "1"
                or not pc.enable_expert_parallel
            ):
                raise ValueError("multi-host experiments require explicit wide EP mode")
            self._lab = None
            from .live import PlannerSlot

            self._wide_planner = PlannerSlot(PolicyLoader(self))
            return
        self._lab = Endpoint(
            Path(os.environ["GLM_LAB_CONTROL"]),
            pc.data_parallel_rank,
            pc.data_parallel_size,
            PolicyLoader(self),
            lambda: not self.requests and not self.has_requests(),
        )

    def add_request(self, request):
        if self._lab is None:
            return super().add_request(request)
        with self._lab.admission:
            return super().add_request(request)

    def lab_step(self, rpc, target, action, key):
        from .live import store_slot

        if self.requests or self.has_requests():
            if target == "idle" and action == "status":
                return {"busy": True}
            raise ValueError("not drained")
        result = dict(
            rank=self.parallel_config.data_parallel_index,
            instance=self._lab_id,
            pid=os.getpid(),
        )
        if target == "store":
            if self._store_slot is None:
                self._store_slot = store_slot(self.connector)
            result.update(self._store_slot.run(action, key))
        elif target == "gpu":
            (worker,) = rpc("lab_gpu_step", args=(action, key))
            result.update(worker)
        elif target == "graph":
            (worker,) = rpc("lab_graph_step", args=(action, key))
            result.update(worker)
        elif target == "planner" and self._lab is None:
            result.update(self._wide_planner.run(action, key))
        elif target != "idle" or action != "status":
            raise ValueError("unexpected lab operation")
        return result

    @staticmethod
    def wrap_frontend_poller(stack, poller, sockets, payload):
        if os.getenv("GLM_LAB_RESIDENT") != "1":
            return poller
        from .reconnect import Reconnect

        (dealer,) = sockets
        return Reconnect(stack, poller, dealer, payload)

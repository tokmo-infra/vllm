# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in P-only extension of the C300 scheduler. No change to GPU workers."""

import os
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
            or pc.data_parallel_size_local != pc.data_parallel_size
            or pc.pipeline_parallel_size != 1
        ):
            raise ValueError("lab needs a local, async, PP1 Mooncake producer")
        self._lab = Endpoint(
            Path(os.environ["GLM_LAB_CONTROL"]),
            pc.data_parallel_rank,
            pc.data_parallel_size,
            PolicyLoader(self),
            lambda: not self.requests and not self.has_requests(),
        )

    def add_request(self, request):
        with self._lab.admission:
            return super().add_request(request)

    @staticmethod
    def wrap_frontend_poller(stack, poller, sockets, payload):
        if os.getenv("GLM_LAB_RESIDENT") != "1":
            return poller
        from .reconnect import Reconnect

        (dealer,) = sockets
        return Reconnect(stack, poller, dealer, payload)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run in the installed D image without network or GPUs. No live Store needed."""

import argparse
import tempfile
from threading import Event
from types import SimpleNamespace as Obj
from unittest.mock import patch

import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector


def make_pair(client):
    # Omit GPU pool setup, not scheduler selection, admission or the IPC client.
    direct = object.__new__(MooncakeConnectorScheduler)
    direct.is_kv_producer = False
    direct._has_mamba, direct._bounded_replay = True, False
    direct._is_hma_required = False
    direct.kv_cache_config = Obj(transfer_group_ids=(0,))
    direct._lease_reqs, direct._reqs_need_recv = {}, {}
    direct._kv_lease_duration = 60
    store = object.__new__(MooncakeStoreScheduler)
    store.client = client
    store.enable_lookup = store.lookup_async = store.load_async = True
    store.enable_partial_hash_hits = False
    store._block_size, store._store_group_ids = 64, (0,)
    store._load_failed_req_ids, store._unfinished_request_ids = set(), set()
    store._unfinished_requests, store.load_specs = {}, {}

    def child(cls, scheduler):
        connector = object.__new__(cls)
        connector.connector_worker = None
        connector.connector_scheduler = scheduler
        cfg = Obj(
            kv_connector=cls.__name__,
            kv_role="kv_consumer",
            kv_connector_module_path=None,
            kv_connector_extra_config={},
        )
        return (lambda *_: connector, Obj(kv_transfer_config=cfg))

    children = [child(MooncakeConnector, direct), child(MooncakeStoreConnector, store)]
    cfg = Obj(
        kv_transfer_config=Obj(kv_connector_extra_config={}),
        scheduler_config=Obj(disable_hybrid_kv_cache_manager=False),
    )
    with (
        patch.object(MultiConnector, "all_children_support_hma", return_value=True),
        patch.object(
            MultiConnector, "_get_connector_classes_and_configs", return_value=children
        ),
    ):
        multi = MultiConnector(cfg, "scheduler", None)
    return multi, direct, store


def exercise(client, rep, legacy):
    multi, direct, store = make_pair(client)
    blocks = Obj(
        get_block_ids=lambda **_: ([1, 2],),
        get_unhashed_block_ids_all_groups=lambda: ([1, 2],),
    )

    def admit(name, params):
        req = Obj(
            request_id=name,
            num_tokens=129,
            prompt_token_ids=[1] * 129,
            block_hashes=[b"a", b"b"],
            skip_reading_external_kv=False,
            kv_transfer_params=params,
        )
        multi.on_new_request(req)
        return req, multi.get_num_new_matched_tokens(req, 0)

    # Hold the only Store RPC open. No server response until a timeout is proven.
    pending, result = admit("unavailable", None)
    assert result == (None, False)
    assert rep.recv_multipart()[0] == worker.LOOKUP_MSG
    req, selected = admit(
        "direct",
        dict(
            do_remote_prefill=True,
            transfer_id="x",
            remote_engine_id="p",
            remote_bootstrap_addr="p:1",
        ),
    )
    assert "direct" in direct._lease_reqs
    if legacy:
        assert selected == (None, False) and "direct" in client._lookups
    else:
        assert selected == (128, True) and "direct" not in client._lookups
        multi.update_state_after_alloc(req, blocks, 128)
        assert "direct" in direct._reqs_need_recv and not store.load_specs
    print("direct while Store stalled:", selected, flush=True)
    assert isinstance(client._lookups["unavailable"].future.exception(3), TimeoutError)
    assert multi.get_num_new_matched_tokens(pending, 0) == (0, False)
    multi.update_state_after_alloc(pending, blocks, 0)
    assert "unavailable" not in client._lookups
    if legacy:
        assert isinstance(client._lookups["direct"].future.exception(3), TimeoutError)
        assert multi.get_num_new_matched_tokens(req, 0) == (128, True)
        print("LEGACY: direct blocked on unrelated Store lookup")
        return

    # Make the stale reply readable *after* the next send. Delay its valid
    # response until the real libzmq recv has filtered the stale one.
    socket = client.socket

    class Wire:
        send_done = Event()
        filtered = Event()
        poll = socket.poll

        def send_multipart(self, *args, **kwargs):
            socket.send_multipart(*args, **kwargs)
            self.send_done.set()

        def recv(self, **kwargs):
            try:
                return socket.recv(**kwargs)
            except zmq.Again:
                self.filtered.set()
                raise

    wire = Wire()
    with patch.object(client, "socket", wire):
        fallback, result = admit("fallback", None)
        assert result == (None, False)
        assert wire.send_done.wait(2)
        rep.send((64).to_bytes(4, "big"))
        assert rep.recv_multipart()[0] == worker.LOOKUP_MSG
        assert wire.filtered.wait(2)
        rep.send((128).to_bytes(4, "big"))
        assert client._lookups["fallback"].future.result(3).hit_length == 128
        assert multi.get_num_new_matched_tokens(fallback, 0) == (128, True)
        multi.update_state_after_alloc(fallback, blocks, 128)
        assert store.load_specs["fallback"].can_load and not client._lookups
        assert not rep.poll(0)
        print("FIXED: direct admitted; real Again; fallback can_load=128; no resend")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    cfg = Obj(
        kv_transfer_config=Obj(kv_connector_extra_config={"lookup_timeout_s": 1.0})
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        zmq.Context() as ctx,
        ctx.socket(zmq.REP) as rep,
    ):
        addr = f"ipc://{tmp}/test.sock"
        rep.linger = 0
        rep.rcvtimeo = rep.sndtimeo = 2000
        rep.bind(addr)
        with patch.object(worker, "get_zmq_rpc_path_lookup", return_value=addr):
            client = worker.LookupKeyClient(cfg)
        try:
            exercise(client, rep, args.legacy)
        finally:
            client.close()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One disposable vLLM HTTP process, one persistent set of local P engines."""

import asyncio
import contextlib
import fcntl
import multiprocessing as mp
import os
import signal
import socket
import time
import urllib.request
from multiprocessing.connection import wait
from pathlib import Path

from .control import private, receive, send, transact


class Admission:
    """All methods execute on the HTTP event loop. Include streaming bodies."""

    def __init__(self, app, pipe):
        self.app = app
        self.pipe = pipe
        self.active = 0
        self.paused = False

    def command(self):
        op = self.pipe.recv()
        if isinstance(op, dict):
            self.task = asyncio.create_task(self.operation(op))
            return
        if op == "pause" and not self.active:
            self.paused = True
        elif op == "resume":
            self.paused = False
        self.pipe.send((self.paused, self.active))

    async def operation(self, op):
        from .live import Discarded, operate

        try:
            if not self.paused or self.active:
                raise RuntimeError("not drained")
            engine = self.state.engine_client
            size = engine.vllm_config.parallel_config.data_parallel_size
            rows = await operate(engine.engine_core, size, op["target"], op["key"])
            self.pipe.send({"rows": rows})
        except Discarded as exc:
            self.pipe.send({"discarded": str(exc)[:160]})
        except Exception as exc:
            self.pipe.send({"error": str(exc)[:160]})

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            loop = asyncio.get_running_loop()
            loop.add_reader(self.pipe.fileno(), self.command)
            try:
                return await self.app(scope, receive, send)
            finally:
                loop.remove_reader(self.pipe.fileno())
        if self.paused:
            if scope["type"] == "http":
                await send(
                    {"type": "http.response.start", "status": 503, "headers": []}
                )
                await send({"type": "http.response.body", "body": b"lab paused"})
            else:
                await send({"type": "websocket.close"})
            return
        self.active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            self.active -= 1


def worker(pipe, address, sock, args, config):
    from vllm.entrypoints.launchers.api_server import entry
    from vllm.v1.engine.core_client import EngineCoreClient
    from vllm.v1.utils import run_api_server_worker_proc

    original = entry.serve_http

    async def serve(app, **kwargs):
        wrapped = Admission(app, pipe)
        wrapped.state = app.state
        wrapped.routes = app.routes
        return await original(wrapped, **kwargs)

    # Stop just before MPClient adopts the IPC listeners. Config, tokenizer
    # and renderer are private to this spawned process. The old API still
    # owns all connections until the supervisor drains and retires it.
    factory = EngineCoreClient.make_async_mp_client

    def attach(**kwargs):
        renderer = kwargs["renderer"]
        renderer.start_mm_warmup_in_background()
        renderer._join_mm_warmup()
        pipe.send("imported")
        if pipe.recv() != "start":
            raise RuntimeError("unexpected API activation")
        return factory(**kwargs)

    entry.serve_http = serve
    EngineCoreClient.make_async_mp_client = staticmethod(attach)
    run_api_server_worker_proc(address, sock, args, config)


class Child:
    def __init__(self, spec):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker, args=(child, *spec), name="LabAPI")
        self.proc.start()
        child.close()

    def read(self, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError("API process did not respond")
        return self.pipe.recv()

    def close(self):
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(10)
            if self.proc.is_alive():
                self.proc.kill()
        self.proc.join()
        self.pipe.close()


def healthy(proc, url):
    deadline = time.monotonic() + 60
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while proc.is_alive() and time.monotonic() < deadline:
        try:
            with client.open(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.05)
    raise RuntimeError("new API unavailable; inspect logs, restart lab if necessary")


class Supervisor:
    def __init__(self, root, size, spec, url):
        self.root, self.size, self.spec, self.url = root, size, spec, url
        self.current = self.spare = None

    def close(self):
        for child in self.current, self.spare:
            if child:
                child.close()

    def prepare(self):
        if self.spare:
            raise ValueError("standby already exists")
        child = Child(self.spec)
        try:
            if child.read(90) != "imported":
                raise ValueError("API worker did not import")
            self.spare = child
        except BaseException:
            child.close()
            raise

    def start(self):
        self.current, self.spare = self.spare, None
        self.current.pipe.send("start")

    def idle(self):
        if os.getenv("GLM_LAB_WIDE") == "1":
            return self.dispatch("idle", "status")
        return transact(self.root, self.size, idle=True)["ranks"]

    def dispatch(self, target, key):
        from .live import Discarded

        self.current.pipe.send(dict(target=target, key=key))
        reply = self.current.read(90)
        if "discarded" in reply:
            raise Discarded(reply["discarded"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["rows"]

    def pause(self):
        self.current.pipe.send("pause")
        if self.current.read(3) != (True, 0):
            raise ValueError("HTTP busy")

    def resume(self):
        self.current.pipe.send("resume")
        if self.current.read(3)[0]:
            raise RuntimeError("failed to resume API")

    def live(self, op):
        from .live import Discarded

        if getattr(self, "uncertain", False):
            raise RuntimeError("ambiguous transaction: restart the lab group")
        self.pause()
        try:
            rows = self.dispatch(op["target"], op["key"])
        except Discarded:
            self.resume()
            raise
        except Exception:
            self.uncertain = True
            raise
        self.resume()
        return rows

    def replace(self):
        if getattr(self, "uncertain", False):
            raise RuntimeError("ambiguous transaction: restart the lab group")
        old = self.current
        if not self.spare or not self.spare.proc.is_alive():
            raise ValueError("prepare a new standby first")
        old.pipe.send("pause")
        try:
            if old.read(3) != (True, 0):
                raise ValueError("HTTP busy")
            before = self.idle()
        except Exception:
            old.pipe.send("resume")
            if old.read(3)[0]:
                raise RuntimeError("could not resume HTTP") from None
            raise
        old.proc.terminate()
        old.proc.join(15)
        if old.proc.exitcode not in (0, -signal.SIGTERM):
            raise RuntimeError("unclean API exit; stop lab")
        old.pipe.close()
        self.start()
        healthy(self.current.proc, self.url)
        if os.getenv("GLM_LAB_WIDE") == "1":
            after = self.live({"target": "idle", "key": "status"})
        else:
            after = self.idle()
        if before != after:
            raise RuntimeError("engine identity or policy changed")
        return before

    def handle(self, op):
        start = time.monotonic()
        previous = self.current.proc.pid
        rows = None
        if isinstance(op, dict):
            rows = self.live(op)
        elif op == "prepare":
            self.prepare()
        elif op == "switch":
            rows = self.replace()
        elif op == "discard":
            if self.spare:
                self.spare.close()
                self.spare = None
        elif op != "status":
            raise ValueError("unknown command")
        return dict(
            op=op,
            previous=previous,
            api=self.current.proc.pid,
            spare=self.spare.proc.pid if self.spare else None,
            ranks=rows,
            elapsed_ms=(time.monotonic() - start) * 1000,
        )

    def run(self, watch):
        path = self.root / "supervisor.sock"
        with socket.socket(socket.AF_UNIX) as listener:
            path.unlink(missing_ok=True)
            listener.bind(str(path))
            listener.listen(2)
            try:
                while True:
                    ready = wait([listener, self.current.proc.sentinel, *watch])
                    if ready != [listener]:
                        raise RuntimeError("resident service child exited")
                    conn, _ = listener.accept()
                    with contextlib.suppress(OSError), conn, conn.makefile("rwb") as io:
                        conn.settimeout(3)
                        try:
                            op = receive(io)["op"]
                            with (self.root / "screen.lock").open("a") as file:
                                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                reply = self.handle(op)
                        except Exception as exc:
                            reply = {"error": str(exc)[:160]}
                        send(io, reply)
            finally:
                path.unlink(missing_ok=True)


def launch(args):
    import vllm
    from vllm.entrypoints.common.cli_args import propagate_flash_late_interaction
    from vllm.entrypoints.launchers.launcher import setup_server
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.engine.utils import bind_engine_zmq_listeners, launch_core_engines
    from vllm.v1.executor import Executor

    if (
        "wrap_frontend_poller"
        not in EngineCoreProc.process_input_sockets.__code__.co_consts
    ):
        raise RuntimeError("missing lab EngineCore reconnect hook")
    wide = os.getenv("GLM_LAB_WIDE") == "1"
    if args.model_tag:
        args.model = args.model_tag
    if wide and args.headless:
        from vllm.entrypoints.cli.serve import run_headless

        os.environ["GLM_LAB_RESIDENT"] = "1"
        args.api_server_count = 0
        return run_headless(args)
    if (
        args.api_server_count != 1
        or args.headless
        or args.uds
        or args.ssl_keyfile
        or args.scheduler_cls != "glm_lab.scheduler.LabScheduler"
        or args.grpc
        or args.data_parallel_external_lb
        or args.data_parallel_hybrid_lb
        or args.enable_elastic_ep
        or args.data_parallel_backend != "mp"
    ):
        raise ValueError("expected one local lab HTTP API with internal DP")
    os.environ["GLM_LAB_RESIDENT"] = "1"
    root = Path(os.environ["GLM_LAB_CONTROL"])
    private(root)
    with contextlib.ExitStack() as stack:
        owner = stack.enter_context((root / "supervisor.lock").open("a"))
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        address, sock = setup_server(args, reuse_port=False)
        stack.callback(sock.close)
        engine = vllm.AsyncEngineArgs.from_cli_args(args)
        propagate_flash_late_interaction(args, engine)
        engine._api_process_count, engine._api_process_rank = 1, -1
        cfg = engine.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
        pc = cfg.parallel_config
        if (
            pc.data_parallel_size != pc.data_parallel_size_local
        ) != wide or pc.local_engines_only:
            raise ValueError("wide EP needs a single internal LB and explicit opt-in")
        listeners = bind_engine_zmq_listeners(cfg, 1)
        rx, tx = listeners.inputs[0], listeners.outputs[0]
        for listener in (rx, tx):
            stack.callback(listener.cleanup)
            if not listener.address.startswith("tcp://" if wide else "ipc://"):
                raise ValueError("unexpected listener transport")
        with launch_core_engines(
            cfg,
            Executor.get_class(cfg),
            not args.disable_log_stats,
            listeners.addresses,
        ) as live:
            manager = live.engine_manager
            coordinator = live.coordinator
            if coordinator:
                stack.callback(coordinator.shutdown)
            # Give the four ranks time to close transfer workers and shared
            # memory on a full stop. API-only replacements never stop them.
            stack.callback(manager.shutdown, timeout=max(20, cfg.shutdown_timeout))
            config = dict(
                input_address=rx.address,
                output_address=tx.address,
                input_listener=rx.socket,
                output_listener=tx.socket,
                client_count=1,
                client_index=0,
            )
            if coordinator:
                config["stats_update_address"] = coordinator.get_stats_publish_address()
            if live.tensor_queue is not None:
                raise ValueError("tensor IPC unsupported")
            host = args.host if args.host not in (None, "0.0.0.0") else "127.0.0.1"
            api = Supervisor(
                root,
                pc.data_parallel_size,
                (address, sock, args, config),
                f"http://{host}:{args.port}/health",
            )
            stack.callback(api.close)
            api.prepare()
            api.start()
            live.watched_frontend_processes = [api.current.proc]
        healthy(api.current.proc, api.url)
        watch = [p.sentinel for p in manager.processes]
        if coordinator:
            watch.append(coordinator.proc.sentinel)
        api.run(watch)


def main():
    from vllm.entrypoints.cli.main import main as cli
    from vllm.entrypoints.cli.serve import ServeSubcommand

    def stop(*args):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)
    ServeSubcommand.cmd = staticmethod(launch)
    cli()


if __name__ == "__main__":
    main()

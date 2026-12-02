# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select a second FULL graph for eligible target-model batches on a local DEP group."""

import hashlib
import importlib.util
import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import regex as re

from .packing import (
    EXPERTS,
    INTERMEDIATE,
    MAX_LOCAL_EXPERTS,
    MAX_WORLD,
    TOPK,
    H,
    alias_weights,
    layer_bytes,
    local_experts,
    save_raw_globals,
)
from .policy import (
    CAPACITY,
    graph_key,
    is_candidate,
    local_vote,
    parse_selection,
)
from .snapshot import start_snapshot_reader
from .topology import cuda_uuid, topology_error

ROOT = Path("/r6-sharedprecision")
STOCK_SOURCES = (
    (
        "model_executor/layers/quantization/utils/flashinfer_fp4_moe.py",
        "5fb2ecf9f6b4a0fc3d1f834423b8a148249d6647bacaf54b701ea4e8a5b1a300",
    ),
    (
        "model_executor/layers/quantization/utils/nvfp4_utils.py",
        "08e6157f52d6c48e8f3ce108c13e5a002fb308ce2d1099b176334154d39eec84",
    ),
    (
        "model_executor/layers/quantization/utils/quant_utils.py",
        "07bd06c084ec25a605f6a0bf1257390cab2d763eddd4657463a495e1d480b781",
    ),
    (
        "model_executor/layers/fused_moe/oracle/nvfp4.py",
        "19e0da642a357978521b73591476d37d14bbd850a178a9de322506a855da71b7",
    ),
    (
        "model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py",
        "82e1784f277df2d4e079b61c3af68fa11375e0f71f6cd9a7a95111c885e75963",
    ),
)
ARTIFACT_PINS = ROOT / "artifact-pins.json"
VARIANT = "sharedprecision-dep-v1-p2p"
CUTLASS = "8afe2324345a0be3d42525b99fcd4e6c491c936dee40c01f66b95a0585af4eb6"
CHECKPOINT = "660414e8300728ba80062e6a3c81cb76a65e2ab136ac9e9ceb450ba0c51c3c0d"
LOADING = ContextVar("r6_native_loading", default=None)
RECORDING = ContextVar("r6_native_recording", default=None)
_ATTEMPTED = False
logger = logging.getLogger(__name__)


def file_sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_author(world, local):
    so, wrapper = ROOT / "native.so", ROOT / "sm120_fp4.py"
    pins = json.loads(ARTIFACT_PINS.read_bytes())
    require(
        pins.get("variant") == VARIANT and pins.get("geometry_abi") == 3,
        "Incompatible baked native manifest",
    )
    for key, path in (("so_sha256", so), ("wrapper_sha256", wrapper)):
        require(
            re.fullmatch(r"[0-9a-f]{64}", pins[key]) and file_sha(path) == pins[key],
            f"Native artifact pin mismatch: {path.name}",
        )
    spec = importlib.util.spec_from_file_location("_r6_native_geom3", wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key = "DG_SM120_FP4_MEGA_MOE_SO_NVFP4"
    old = os.environ.get(key)
    os.environ[key] = str(so)
    try:
        ext = module._ext("nvfp4")
        require(
            ext.nvfp4
            and ext.max_world == MAX_WORLD
            and ext.nvfp4_geometry_abi == 3
            and ext.max_local_experts == MAX_LOCAL_EXPERTS
            and ext.nvfp4_weight_layout == "flashinfer-cutlass-stock-v1"
            and ext.nvfp4_precision == "stock-boundaries-v1-p2p"
            and ext.nvfp4_variant == VARIANT
            and ext.supports_stock_geometry(
                world, local, CAPACITY, H, INTERMEDIATE, TOPK
            ),
            "Incompatible native extension ABI or CAP",
        )
    finally:
        if old is None:
            os.environ.pop(key)
        else:
            os.environ[key] = old
    return module, (pins["so_sha256"], pins["wrapper_sha256"])


class NativeMoE:
    def __init__(self, worker):
        from vllm.distributed.parallel_state import get_dp_group

        self.worker = worker
        self.dp = get_dp_group()
        self.rank, self.group = self.dp.rank_in_group, self.dp.cpu_group
        self.world = len(self.dp.ranks)
        self.raw_globals = {}
        self.runners, self.packs, self.errors = {}, {}, []
        self.author = self.ipc = None
        self.uuid = self.boot_id = ""
        self.blocked = []
        self.ready = False

    @classmethod
    def create(cls, worker):
        from torch import distributed as dist

        # With no EP there is no native setup collective to enter.
        if not worker.parallel_config.enable_expert_parallel:
            logger.warning("R6_NATIVE_FALLBACK phase=preflight reason=EP_disabled")
            return None
        native = cls(worker)
        error, choice = None, None
        try:
            native.preflight()
            choice = (
                native.run,
                native.layers,
                native.buckets,
                native.spec_method,
                native.width,
                native.world,
                native.local,
                CAPACITY,
                native.min_kv_blocks,
                native.min_free_mib,
                native.artifact_shas,
            )
        except Exception as exc:
            error = repr(exc)
        votes = native.gather_startup(
            dict(
                rank=native.rank,
                global_rank=dist.get_rank(),
                boot_id=native.boot_id,
                uuid=native.uuid,
                blocked=native.blocked,
                error=error,
                choice=choice,
            )
        )
        error = topology_error(votes, native.dp.ranks)
        if error:
            logger.warning("R6_NATIVE_FALLBACK phase=preflight reason=%s", error)
            return None
        return native

    def preflight(self):
        import torch

        from vllm import envs
        from vllm.distributed.parallel_state import get_ep_group

        self.run = os.environ["R6_NATIVE_RUN"]
        self.width = self.worker.num_speculative_steps + 1
        self.layers, self.buckets = parse_selection(
            os.getenv("R6_NATIVE_LAYERS", "all"),
            os.getenv("R6_NATIVE_BUCKETS", "auto"),
            self.width,
        )
        self.min_kv_blocks = int(os.environ["R6_SHAREDPRECISION_MIN_KV_BLOCKS"])
        self.min_free_mib = int(os.environ["R6_SHAREDPRECISION_MIN_FREE_MIB"])
        self.local = local_experts(self.world)
        ep = get_ep_group()
        require(
            ep.ranks == self.dp.ranks
            and ep.rank_in_group
            == self.rank
            == self.worker.dp_rank
            == self.group.rank(),
            "Expected identical ordered EP and DP groups",
        )
        self.raw_bytes, self.stock_bytes = layer_bytes(self.local)
        w = self.worker
        pc, cfg = w.parallel_config, w.vllm_config
        self.spec_method = getattr(cfg.speculative_config, "method", None)
        require(
            os.getenv("VLLM_QWEN38_PD_ROLE") == "decode"
            and self.spec_method in ("dflash", "mtp")
            and 2 <= self.width <= CAPACITY
            and not w.pd_context_only
            and not w.model_config.enable_sleep_mode
            and not cfg.aux_output_config.enabled
            and w.lora_config is None
            and pc.enable_expert_parallel
            and pc.expert_placement_strategy == "linear"
            and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
            and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
            and not (
                pc.enable_eplb
                or pc.enable_elastic_ep
                or pc.enable_fault_tolerance
                or pc.eplb_config.num_redundant_experts
                or pc.use_ubatching
                or pc.use_sequence_parallel_moe
                or pc.enable_batch_sharded_sampling
            )
            and pc.all2all_backend == "allgather_reducescatter"
            and cfg.compilation_config.mode.name == "NONE"
            and cfg.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
            and envs.VLLM_MOE_SKIP_PADDING,
            "Unsupported D configuration for native FULL",
        )
        require(
            file_sha("/model/model.safetensors.index.json") == CHECKPOINT,
            "NVFP4 checkpoint changed",
        )
        self.boot_id = cuda_uuid(
            Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        )
        idx = torch.accelerator.current_device_index()
        require(
            w.device.type == "cuda"
            and idx == w.device.index
            and torch.cuda.get_device_capability(idx) == (12, 0),
            "Expected the worker's actual SM120 CUDA device",
        )
        self.uuid = cuda_uuid(torch.cuda.get_device_properties(idx).uuid)
        for other in range(torch.accelerator.device_count()):
            if idx != other and not torch.cuda.can_device_access_peer(idx, other):
                self.blocked.append(
                    cuda_uuid(torch.cuda.get_device_properties(other).uuid)
                )
        root = Path(__file__).resolve().parents[1]
        for rel, expected in STOCK_SOURCES:
            require(
                file_sha(root / rel) == expected, f"Stock layout source changed: {rel}"
            )
        require(
            self.min_kv_blocks > 0 and self.min_free_mib >= 1024, "Bad KV/free floor"
        )
        self.author, self.artifact_shas = load_author(self.world, self.local)

    def gather_startup(self, value):
        from torch import distributed as dist

        values = [None] * self.world
        dist.all_gather_object(values, value, group=self.group)
        return values

    @contextmanager
    def loading(self):
        token = LOADING.set(self if self.author is not None else None)
        try:
            yield
        finally:
            LOADING.reset(token)

    def finish_load(self, model):
        import torch

        global _ATTEMPTED
        try:
            main = model.language_model.model.layers
            require(
                set(self.packs) == set(self.layers), "Missing raw NVFP4 layer packs"
            )
            for i in self.layers:
                runner = main[i].mlp.experts
                require(runner is self.runners[i], f"Layer {i}: wrong main MoE")
                layer = runner.routed_experts
                current = alias_weights(layer, self.local)
                w13, w2, scales = self.packs[i]
                require(
                    all(
                        old is new and old.device == self.worker.device
                        for old, new in zip(
                            (*w13, *w2), (*current[0], *current[1]), strict=True
                        )
                    )
                    and scales.device == self.worker.device
                    and not self.raw_globals,
                    f"Layer {i}: aliases or globals moved after weight loading",
                )
                quant = layer.quant_method
                pf = quant.moe_kernel.prepare_finalize
                require(
                    type(quant.moe_kernel.fused_experts).__name__ == "FlashInferExperts"
                    and type(pf).__name__ == "MoEPrepareAndFinalizeNaiveDPEPModular"
                    and not (
                        pf.supports_async()
                        or pf.output_is_reduced()
                        or quant.is_monolithic
                        or runner.do_naive_dispatch_combine
                    ),
                    f"Layer {i}: stock path is not modular AgRs/CUTLASS",
                )
            self.workspace_bytes = self.author._ext("nvfp4").p2p_workspace_bytes(
                self.world,
                self.local,
                CAPACITY,
                H,
                INTERMEDIATE,
                TOPK,
            )
            free, _ = torch.accelerator.get_memory_info(self.worker.device)
            require(
                free >= self.workspace_bytes + self.min_free_mib * 2**20,
                "Insufficient free memory for native workspace plus reserve",
            )
        except Exception as error:
            self.errors.append(f"load: {error!r}")
        votes = self.gather_startup(tuple(self.errors))
        if any(votes):
            logger.warning("R6_NATIVE_FALLBACK phase=weights reason=%s", votes)
            self.discard_weights()
            return False
        require(not _ATTEMPTED, "Native IPC requires a fresh D worker group")
        _ATTEMPTED = True
        try:
            self.ipc = self.author.Sm120Fp4MegaMoeBuffer(
                self.group,
                "nvfp4",
                EXPERTS,
                CAPACITY,
                TOPK,
                H,
                INTERMEDIATE,
                transport="p2p",
            )
        except self.author.PeerUnavailable as error:
            logger.warning("R6_NATIVE_FALLBACK phase=ipc reason=%s", error)
            self.discard_weights()
            return False
        require(
            not self.ipc.gin_mask
            and self.ipc.world == self.world
            and self.ipc.num_local_experts == self.local
            and self.ipc.num_max_tokens_per_rank == CAPACITY,
            "Registered CUDA IPC geometry differs from admission",
        )
        logger.info(
            "R6_NATIVE_TOPOLOGY run=%s rank=%d ep=%d local_experts=%d uuid=%s "
            "ipc_verified=true cap=%d workspace_bytes=%d method=%s draft_steps=%d",
            self.run,
            self.rank,
            self.world,
            self.local,
            self.uuid,
            CAPACITY,
            self.workspace_bytes,
            self.spec_method,
            self.worker.num_speculative_steps,
        )
        for i, runner in self.runners.items():
            runner._r6_native_layer = i
        return True

    def discard_weights(self):
        for runner in self.runners.values():
            layer = runner.routed_experts
            if hasattr(layer, "_r6_native_raw_layer"):
                del layer._r6_native_raw_layer
        self.packs.clear()
        self.raw_globals.clear()

    def capture_buckets(self, descriptors, width):
        eligible = width == self.width and self.worker.adaptive_verification is None
        keys = tuple(graph_key(d) for d in descriptors)
        selected = tuple(
            sorted(
                d.num_tokens
                for d in descriptors
                if is_candidate(d, self.buckets, self.width)
            )
        )
        eligible = (
            eligible
            and bool(selected)
            and len(set(selected)) == len(selected)
            and (not self.buckets or selected == self.buckets)
        )
        plan = (eligible, keys, self.width, selected)
        votes = self.gather_startup(plan)
        if not eligible or any(v != plan for v in votes):
            logger.warning("R6_NATIVE_FALLBACK phase=graph_plan reason=%s", votes)
            self.release_before_capture()
            self.buckets = ()
            return ()
        self.buckets = selected
        return self.buckets

    def release_before_capture(self):
        # No native graph exists yet. Close every import before freeing exports.
        for action in (self.ipc.ext.close_p2p_imports, self.ipc.ext.free_p2p_local):
            error = None
            try:
                action()
            except Exception as exc:
                error = repr(exc)
            votes = self.gather_startup(error)
            require(not any(votes), f"Unsafe CUDA IPC rollback: {votes!r}")
        self.ipc = None
        for runner in self.runners.values():
            del runner._r6_native_layer
        self.discard_weights()

    @contextmanager
    def recording(self, mask):
        import torch

        require(
            RECORDING.get() is None
            and mask.is_cuda
            and mask.dtype == torch.bool
            and mask.ndim == 1
            and mask.is_contiguous(),
            "Native FULL capture needs the persistent GPU padding mask",
        )
        seen = []
        token = RECORDING.set((self, mask, seen))
        try:
            yield
            require(
                tuple(seen) == self.layers,
                f"Unexpected native graph layer order: {seen}",
            )
        finally:
            RECORDING.reset(token)

    def vote(self, state, requests, *, dummy, profile, rows, width):
        if not self.ready or not self.buckets:
            return 0
        return local_vote(
            state,
            requests,
            dummy=dummy,
            profile=profile,
            rows=rows,
            width=width,
            expected_width=self.width,
            max_bucket=self.buckets[-1],
        )

    def finish_capture(self, manager):
        import torch

        try:
            graphs = manager._r6_native_graphs
            keys = sorted(graph_key(d) for d in graphs)
            require(
                sorted(d.num_tokens for d in graphs) == list(self.buckets)
                and all(
                    d in manager.graphs and is_candidate(d, self.buckets, self.width)
                    for d in graphs
                ),
                f"Missing stock/native FULL twins (requested {self.buckets}, "
                f"recorded {keys})",
            )
            mapped = {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "fused_moe_120.so" in line
            }
            require(
                len(mapped) == 1 and file_sha(next(iter(mapped))) == CUTLASS,
                f"Mapped stock CUTLASS changed: {mapped!r}",
            )
            torch.accelerator.synchronize(self.worker.device)
            free, _ = torch.accelerator.get_memory_info(self.worker.device)
            blocks = self.worker.kv_cache_config.num_blocks
            require(
                free >= self.min_free_mib * 2**20,
                f"Post-capture free bytes {free} below {self.min_free_mib} MiB floor",
            )
            require(
                blocks >= self.min_kv_blocks,
                f"KV block count {blocks} below {self.min_kv_blocks} floor",
            )
            counters = self.ipc.ext.counters()
            require(
                counters[3] == counters[5] == 0, "Unexpected execution during capture"
            )
            start_snapshot_reader(self)
            result = (keys, None)
        except Exception as error:
            result = (None, repr(error))
        votes = self.gather_startup(result)
        require(
            all(v == result and v[1] is None for v in votes),
            f"EP capture veto: {votes!r}",
        )
        self.ready = True
        pack_bytes = sum(scales.nbytes for _, _, scales in self.packs.values())
        require(
            pack_bytes == len(self.layers) * self.raw_bytes, "Unexpected raw scale size"
        )
        logger.info(
            "R6_SHAREDPRECISION_MEMORY rank=%s aliases=%s shared_weight_bytes=%s "
            "raw_global_bytes=%s kv_blocks=%s free_bytes=%s",
            self.rank,
            len(self.layers) * 4,
            len(self.layers) * self.stock_bytes,
            pack_bytes,
            blocks,
            free,
        )
        logger.info(
            "R6_NATIVE_READY run=%s rank=%d layers=%s buckets=%s cap=%d "
            "pack_bytes=%d free_bytes=%d native_sha=%s",
            self.run,
            self.rank,
            self.layers,
            self.buckets,
            CAPACITY,
            pack_bytes,
            free,
            self.artifact_shas[0],
        )


def tag_layer(layer, index):
    native = LOADING.get()
    if native is None or index not in native.layers:
        return
    try:
        require(
            index not in native.runners
            and layer.mlp.shared_expert is not None
            and not layer.mlp.is_fused_shared_expert_enabled,
            f"Layer {index}: expected separate shared expert",
        )
        runner = native.runners[index] = layer.mlp.experts
        runner.routed_experts._r6_native_raw_layer = index
    except Exception as error:
        native.errors.append(repr(error))


def pack_for_native(layer, index, preprocessed):
    native = LOADING.get()
    if native is None or native.runners[index].routed_experts is not layer:
        return
    try:
        require(index not in native.raw_globals, f"Layer {index}: duplicate raw scales")
        native.raw_globals[index] = save_raw_globals(
            native.author,
            native.runners[index],
            native.rank,
            native.world,
            preprocessed=preprocessed,
        )
    except Exception as error:
        native.errors.append(f"layer {index}: {error!r}")


def bind_stock_weights(layer, index):
    native = LOADING.get()
    if native is None or index not in native.raw_globals:
        return
    try:
        w13, w2 = alias_weights(layer, native.local)
        native.packs[index] = (w13, w2, native.raw_globals.pop(index))
    except Exception as error:
        native.errors.append(f"layer {index}: {error!r}")


def maybe_native(runner, x, ids, weights):
    """Return the routed output during native graph capture, else use stock."""
    import torch

    binding = RECORDING.get()
    if binding is None:
        return None
    native, mask, seen = binding
    i = getattr(runner, "_r6_native_layer", None)
    if native.runners.get(i) is not runner:
        return None
    rows = mask.numel()
    require(
        rows in native.buckets
        and rows <= native.ipc.num_max_tokens_per_rank
        and tuple(x.shape) == (rows, H)
        and x.dtype == torch.bfloat16
        and tuple(ids.shape) == (rows, TOPK)
        and weights.shape == ids.shape
        and x.device == mask.device == ids.device == weights.device,
        f"Layer {i}: invalid graph tensor contract",
    )
    seen.append(i)
    # Read the live mask from the same device addresses on every replay.
    ids = ids.to(torch.int32).masked_fill(mask[:, None], -1).contiguous()
    weights = weights.to(torch.float32).masked_fill(mask[:, None], 0).contiguous()
    w13, w2, scales = native.packs[i]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    return native.author.fp4_mega_moe_sm120(
        out,
        x.contiguous(),
        ids,
        weights,
        w13,
        w2,
        native.ipc,
        scales,
        tile_tokens=8,
    )

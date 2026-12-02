# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek

# SM120 (RTX PRO 6000 / 6000D) decode MegaMoE: FP4 weights and activations,
# SwiGLU, and top-k combine. EP uses PCIe P2P or NCCL GIN for unreachable peers.
# The CUDA kernel builds a separate SM120a torch extension for each format:
# - mxfp4: E2M1 with one UE8M0 scale per 32 weights or activations.
# - nvfp4: E2M1 with one UE4M3 scale per 16 values, plus fp32 dequant scales.
#   W13 and W2 use one per expert (weight_scale_2); FC1 and FC2 inputs use
#   one per tensor (input_scale), identical across ranks.
# - w4a8: MXFP4 weights with MXFP8 activations (E4M3, UE8M0 per 32 values).
# Dispatch quantizes each token once and pushes its top-k copies to the owners.
# Swap-AB mma.sync kind::mxf4nvf4 m16n8k64 runs FC1, SwiGLU, and FC2; the
# bf16 partials return to the source rank to be combined. Epoch-tagged flags
# avoid cross-rank barriers. The path is graph-safe, with one buffer per format
# per process.

from __future__ import annotations

import importlib.util
import os
import socket
import sys

import torch
import torch.distributed as dist

_IMPLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "include",
    "deep_gemm",
    "impls",
)
_SRC = os.path.join(_IMPLS, "sm120_fp4_mega_moe.cu")
_GIN_SRC = os.path.join(
    _IMPLS, "sm120_fp4_mega_moe_gin.cu"
)  # NIC transport session (host only)
FORMATS = {"mxfp4": 32, "nvfp4": 16, "w4a8": 32}  # format -> values per block scale
# 'p2p' uses CUDA IPC for every peer. Other modes use an NCCL window and
# a per-pair table (sm120_fp4_transport.py) to choose P2P stores (LSA) or GIN.
# NCCL's peer mapping determines which pairs can use P2P. On CX8 hosts, for
# example, listing all eight NICs in NCCL_IB_HCA can restrict P2P to one socket,
# whereas listing just one NIC can allow it for all pairs.
# - all_gin: every other rank uses GIN.
# - all_lsa: every other rank uses P2P; missing peer mappings are errors.
# - lsa_where_reachable: use P2P for mapped peers and GIN for the rest.
# - auto: rank 0 compares all_gin, all_lsa, lsa_where_reachable, and
#   lsa_where_faster (use P2P if mapped and at least as fast as GIN).
#   It times an all-to-all round of one full call's bytes and keeps a mixed
#   table only if it beats the best uniform one by 3%.
# - tuned: use DG_SM120_TRANSPORT_TABLES, or all_gin when no table is recorded.
#   Set DG_SM120_TRANSPORT_RECORD=1 with auto to record a table.
# A symmetric world-by-world tuple is also accepted (0 SELF, 1 P2P, 2 GIN).
TRANSPORTS = ("p2p", "all_gin", "all_lsa", "lsa_where_reachable", "auto", "tuned")
# NCCL GIN type -> (name, the defines that keep only that backend's device code)
_GIN_BUILDS = {
    2: ("proxy", ["-DNCCL_GIN_GDAKI_ENABLE=0", "-DNCCL_GIN_GPI_ENABLE=0"]),
    3: ("gdaki", ["-DNCCL_GIN_PROXY_ENABLE=0", "-DNCCL_GIN_GPI_ENABLE=0"]),
    4: ("gpi", ["-DNCCL_GIN_PROXY_ENABLE=0", "-DNCCL_GIN_GDAKI_ENABLE=0"]),
}
_GIN_CONTEXTS = 4  # GIN queue-pair sets the CTAs spread their puts over
_EXT = {}
_KEY = {}
_NVFP4_GEOMETRY_ABI = 3


def _check_nvfp4_geometry(hidden: int, inter: int, topk: int) -> None:
    if hidden <= 0 or hidden % 256 or inter <= 0 or inter % 128 or not 1 <= topk <= 16:
        raise ValueError(
            "NVFP4 requires H % 256 == 0, I % 128 == 0 and 1 <= top-k <= 16"
        )


def _nccl():
    # Use the Device API headers and library from the NCCL wheel Torch uses.
    import nvidia.nccl

    root = list(nvidia.nccl.__path__)[0]
    include, library = (
        os.path.join(root, "include"),
        os.path.join(root, "lib", "libnccl.so.2"),
    )
    if not (
        os.path.isfile(os.path.join(include, "nccl_device.h"))
        and os.path.isfile(library)
    ):
        raise RuntimeError(
            "the NIC transport needs NCCL with the Device API "
            f"(nccl_device.h, libnccl.so.2) in {root}"
        )
    return include, library


def _build(name: str, source: str, cflags, nccl: bool):
    # environment variables: sm120_6000d/ENV.md
    from torch.utils.cpp_extension import load

    build_dir = os.path.join(
        os.environ.get(
            "DG_SM120_MEGA_MOE_BUILD_DIR",
            os.path.join(os.path.expanduser("~"), ".deep_gemm", "sm120_mega_moe"),
        ),
        name,
    )
    os.makedirs(build_dir, exist_ok=True)
    extra = {}
    if nccl:
        include, library = _nccl()
        extra = dict(
            extra_include_paths=[include],
            extra_ldflags=[library, f"-Wl,-rpath,{os.path.dirname(library)}"],
        )
    return load(
        name=name,
        sources=[source],
        build_directory=build_dir,
        extra_cuda_cflags=[
            "-gencode=arch=compute_120a,code=sm_120a",
            "-O3",
            "-std=c++20",
            *cflags,
        ],
        **extra,
    )


def _ext(fmt: str, gin_type: int = 0):
    # gin_type: an NCCL GIN type of _GIN_BUILDS (a build with the NIC transport), 0 =
    # P2P only
    key = (fmt, gin_type)
    if key not in _EXT:
        name = f"sm120_fp4_mega_moe_{fmt}" + (
            f"_gin_{_GIN_BUILDS[gin_type][0]}" if gin_type else ""
        )
        so = (
            None
            if gin_type
            else os.environ.get(f"DG_SM120_FP4_MEGA_MOE_SO_{fmt.upper()}")
        )
        build_name = name + f"_geom{_NVFP4_GEOMETRY_ABI}" if fmt == "nvfp4" else name
        if so:
            try:
                spec = importlib.util.spec_from_file_location(build_name, so)
                ext = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(ext)
            except ImportError as exc:
                raise RuntimeError(
                    f"{so}: rebuild the extension as {build_name}"
                ) from exc
        else:
            gin = (
                [
                    "-DSM120_FP4_GIN=1",
                    "-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE",
                    *_GIN_BUILDS[gin_type][1],
                ]
                if gin_type
                else []
            )
            ext = _build(
                build_name,
                _SRC,
                [
                    "--use_fast_math",
                    f"-DSM120_FP4_NV={int(fmt == 'nvfp4')}",
                    f"-DSM120_FP4_A8={int(fmt == 'w4a8')}",
                    *gin,
                ],
                bool(gin_type),
            )
        if (
            fmt == "nvfp4"
            and getattr(ext, "nvfp4_geometry_abi", None) != _NVFP4_GEOMETRY_ABI
        ):
            raise RuntimeError(
                "NVFP4 extension ABI mismatch: rebuild for geometry v3 on every rank"
            )
        _EXT[key] = ext
    return _EXT[key]


def _transport_module():  # by file path, as the tests load this module
    if "transport" not in _EXT:
        spec = importlib.util.spec_from_file_location(
            "sm120_fp4_transport",
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "sm120_fp4_transport.py"
            ),
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # its dataclasses look their module up there
        spec.loader.exec_module(mod)
        _EXT["transport"] = mod
    return _EXT["transport"]


def _gin_session():
    if "session" not in _EXT:
        _EXT["session"] = _build("sm120_fp4_mega_moe_gin_session", _GIN_SRC, [], True)
    return _EXT["session"]


# ------------------------------------------------------------------------
# Weights
# ------------------------------------------------------------------------


def _unpack_e2m1(
    packed: torch.Tensor,
) -> torch.Tensor:  # [E, N, K/2] uint8 -> [E, N, K] codes (low nibble first)
    p = packed.view(torch.uint8)
    return torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)


def _pack_w(
    codes: torch.Tensor,
) -> torch.Tensor:  # [E, N, K] codes (kernel row order) -> m16n8k64 A-fragment layout
    e, n, k = codes.shape
    x = codes.view(
        e, n // 16, 2, 8, k // 64, 2, 4, 4, 2
    )  # [E, nb, half, g, kc, p, c, byte, nibble]
    b = x[..., 0] | (x[..., 1] << 4)  # [E, nb, half, g, kc, p, c, byte]
    return (
        b.permute(0, 1, 4, 3, 6, 5, 2, 7).contiguous().view(e, -1)
    )  # [E, nb, kc, g, c, p, half, byte]


def _pack_w_a8(
    codes: torch.Tensor,
) -> torch.Tensor:  # [E, N, K] codes -> W4A8 layout (two m16n8k32 A fragments)
    e, n, k = codes.shape
    x = codes.view(
        e, n // 16, 2, 8, k // 64, 2, 2, 4, 4
    )  # [E, nb, half, g, kc, s, p, c, j]
    b = x[:, :, 0] | (x[:, :, 1] << 4)
    return b.permute(0, 1, 3, 2, 6, 4, 5, 7).contiguous().view(e, -1)


def _pack_sf(
    sf: torch.Tensor,
) -> torch.Tensor:  # [E, N, K/vec] -> [E, nb, K/(4 vec), 16, 4]
    e, n, ks = sf.shape
    return (
        sf.view(torch.uint8)
        .view(e, n // 16, 16, ks // 4, 4)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(e, -1)
    )


def _l1_rows(intermediate_hidden: int, device) -> torch.Tensor:
    # kernel row -> checkpoint row (gate 0..I-1, up I..2I-1): each 16-row block holds
    # gate rows 8b..8b+7 then up rows
    # 8b..8b+7, so a SwiGLU pair lands in one thread (accumulator rows g and g + 8)
    r = torch.arange(2 * intermediate_hidden, device=device)
    blk, w = r // 16, r % 16
    return torch.where(w < 8, blk * 8 + w, intermediate_hidden + blk * 8 + (w - 8))


def transform_fp4_weights_for_mega_moe_sm120(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    fmt: str,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Checkpoint FP4 -> kernel layout.

    `l1_weights`: w13 [E, 2I, H/2] uint8 packs two E2M1 values per byte,
    low nibble first, with gate rows before up rows. The scale tensor is
    [E, 2I, H/vec] (UE8M0 with vec 32 for MXFP4; E4M3 with vec 16 for NVFP4).
    `l2_weights`: w2 [E, H, I/2] uint8 and scales [E, H, I/vec].
    Output shapes are unchanged; only bytes are permuted. Pass NVFP4 global
    scales to `nvfp4_global_scales`.
    """
    vec = FORMATS[fmt]
    (w13, sf13), (w2, sf2) = l1_weights, l2_weights
    e, two_i, half_h = w13.shape
    hidden, inter = half_h * 2, two_i // 2
    if fmt == "nvfp4":
        _check_nvfp4_geometry(hidden, inter, 1)
        if e <= 0 or two_i % 2 or w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
            raise ValueError("NVFP4 W13/W2 must be nonempty packed uint8 tensors")
        if any(t.dtype not in (torch.uint8, torch.float8_e4m3fn) for t in (sf13, sf2)):
            raise ValueError("NVFP4 block scales must be raw uint8 or E4M3FN bytes")
        if any(
            not t.is_contiguous() or t.device != w13.device
            for t in (w13, sf13, w2, sf2)
        ):
            raise ValueError(
                "NVFP4 checkpoint tensors must be contiguous and on the same device"
            )
        if (
            sf13.shape != (e, two_i, hidden // vec)
            or w2.shape != (e, hidden, inter // 2)
            or sf2.shape != (e, hidden, inter // vec)
        ):
            raise ValueError("NVFP4 W13/W2 scales and values do not match H/I")
    assert sf13.shape == (e, two_i, hidden // vec) and w2.shape == (
        e,
        hidden,
        inter // 2,
    ), (w13.shape, sf13.shape)
    assert sf2.shape == (e, hidden, inter // vec), sf2.shape
    perm = _l1_rows(inter, w13.device)
    pack_w = _pack_w_a8 if fmt == "w4a8" else _pack_w
    return (
        (
            pack_w(_unpack_e2m1(w13)[:, perm]).view(e, two_i, half_h),
            _pack_sf(sf13[:, perm]).view(e, two_i, hidden // vec),
        ),
        (
            pack_w(_unpack_e2m1(w2)).view(e, hidden, inter // 2),
            _pack_sf(sf2).view(e, hidden, inter // vec),
        ),
    )


def nvfp4_global_scales(
    fc1_input_scale: float,
    fc2_input_scale: float,
    w13_scale_2: torch.Tensor,
    w2_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Pack this rank's fp32 NVFP4 dequant scales at load.

    The output contains 2 + 2 * local experts values.
    """
    head = torch.tensor(
        [fc1_input_scale, fc2_input_scale],
        dtype=torch.float32,
        device=w13_scale_2.device,
    )
    return torch.cat(
        [head, w13_scale_2.float().flatten(), w2_scale_2.float().flatten()]
    ).contiguous()


def _clamp(activation_clamp: float | None) -> float:
    return float(activation_clamp) if activation_clamp is not None else 3.0e38


# ------------------------------------------------------------------------
# EP
# ------------------------------------------------------------------------


class PeerUnavailable(RuntimeError):
    """All ranks rolled back startup IPC; using the stock graph is safe."""


def register_p2p(ext, key, gather):
    """Exchange a status on every phase before any rank proceeds or rolls back."""

    def phase(fn):
        try:
            value = (fn(), None)
        except Exception as exc:
            value = (None, repr(exc))
        votes = gather(value)
        return [result for result, _ in votes], [e for _, e in votes if e]

    handles, errors = phase(lambda: ext.init(*key))
    if not errors:
        _, errors = phase(lambda: ext.open_peers(handles))
    if not errors:
        _, errors = phase(ext.write_peer_probe)
    if not errors:
        _, errors = phase(ext.check_peer_probe)
    if not errors:
        _, errors = phase(ext.finish_peer_probe)
    if not errors:
        return
    # Collective close before any exported region is freed. A failed rollback
    # is fatal: no live context or possibly imported buffer can be reused.
    _, close_errors = phase(ext.close_p2p_imports)
    if close_errors:
        raise RuntimeError(f"Unsafe CUDA IPC rollback (close): {close_errors}")
    _, free_errors = phase(ext.free_p2p_local)
    if free_errors:
        raise RuntimeError(f"Unsafe CUDA IPC rollback (free): {free_errors}")
    raise PeerUnavailable(f"Native CUDA IPC admission failed: {errors}")


class Sm120Fp4MegaMoeBuffer:
    """Provide peer-visible pools for expert inputs, routing and combine.

    Each rank allocates one CUDA IPC buffer in p2p mode, or one NCCL window
    with a per-pair table in other modes (which require ProcessGroupNCCL).
    All ranks must build the buffer before CUDA graph capture.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        fmt: str,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        transport: str = "p2p",
    ):
        assert fmt in FORMATS, fmt
        assert transport in TRANSPORTS or isinstance(transport, (tuple, list)), (
            transport
        )
        self.group, self.fmt = group, fmt
        self.rank, self.world = group.rank(), group.size()
        if fmt == "nvfp4":
            _check_nvfp4_geometry(hidden, intermediate_hidden, num_topk)
            if not 1 <= self.world <= 16 or not 0 <= self.rank < self.world:
                raise ValueError("NVFP4 requires a member of a group of 1 to 16 ranks")
            if (
                num_experts % self.world
                or not 1 <= num_experts // self.world <= 256
                or num_max_tokens_per_rank <= 0
                or num_topk > num_experts
            ):
                raise ValueError(
                    "invalid NVFP4 expert count, route width or token capacity"
                )
        if fmt == "nvfp4" and transport != "p2p":
            raise ValueError("This NVFP4 extension supports single-host IPC P2P only")
        assert num_experts % self.world == 0
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.world
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.transport = (
            "p2p"
            if self.world == 1
            else (tuple(transport) if isinstance(transport, list) else transport)
        )
        self.transport_table, self.transport_report, self.gin_mask = None, None, 0
        key = (
            self.rank,
            self.world,
            self.num_local_experts,
            num_max_tokens_per_rank,
            hidden,
            intermediate_hidden,
            num_topk,
        )
        if fmt == "nvfp4" and fmt not in _KEY:
            # Initialization only: the peer layout must agree before publishing
            # pointers.
            signature = (key[1:], self.transport, _NVFP4_GEOMETRY_ABI)
            signatures = [None] * self.world
            dist.all_gather_object(signatures, signature, group=group)
            if any(other != signature for other in signatures):
                raise ValueError(
                    "NVFP4 peer geometry, transport or wire ABI differs across ranks"
                )
        if fmt not in _KEY:
            if self.transport == "p2p":
                ext = _ext(fmt)
                if fmt == "nvfp4":
                    if not ext.supports_stock_geometry(
                        self.world,
                        self.num_local_experts,
                        num_max_tokens_per_rank,
                        hidden,
                        intermediate_hidden,
                        num_topk,
                    ):
                        raise ValueError(
                            "Unsupported Qwen NVFP4 EP geometry or capacity"
                        )

                    def gather(value):
                        values = [None] * self.world
                        dist.all_gather_object(values, value, group=group)
                        return values

                    register_p2p(ext, key, gather)
                else:
                    handle = ext.init(*key)
                    handles = [None] * self.world
                    dist.all_gather_object(handles, handle, group=group)
                    ext.open_peers(handles)
            else:
                ext = self._init_window(key)
            _KEY[fmt] = (key + (self.transport,), ext, group)
        assert _KEY[fmt][0] == key + (self.transport,), (
            f"one SM120 {fmt} MegaMoE buffer per process: {_KEY[fmt][0]}"
        )
        if fmt == "nvfp4" and _KEY[fmt][2] is not group:
            raise ValueError(
                "NVFP4 cannot reuse its peer buffer with a different process group"
            )
        self.ext = _KEY[fmt][1]

    def _init_window(self, key):
        """Create one symmetric NCCL window with a P2P/GIN transport table."""
        T = _transport_module()
        group, rank, world = self.group, self.rank, self.world
        dist.barrier(group=group)  # ProcessGroupNCCL creates its communicator lazily
        backend = group._get_backend(torch.device("cuda"))
        if not hasattr(backend, "_comm_ptr"):
            raise RuntimeError(
                f"transport '{self.transport}' needs a ProcessGroupNCCL group"
            )
        comm = int(backend._comm_ptr())
        session = _gin_session()
        gin_type = int(session.gin_type(comm, rank, world))
        handle = session.create(
            comm, rank, world, int(_ext(self.fmt).window_bytes(*key)), _GIN_CONTEXTS
        )
        base, win, dev_comm, contexts = (int(v) for v in session.info(handle))
        peers = [int(p) for p in session.peers(handle)]
        gin_ok = dev_comm != 0 and gin_type in _GIN_BUILDS
        pair_ok = T.gather_lsa_pair_matrix([p != 0 for p in peers], group)
        spec, report = self.transport, None
        if spec == "auto":
            feasible = T.build_candidates(world, pair_ok, gin_ok, {}, {})
            if gin_ok and len(feasible) > 1:  # the probe runs on the GIN build
                probe_ext = _ext(self.fmt, gin_type)
                probe_ext.window_bytes(*key)
                token_row = (
                    self.hidden // (1 if self.fmt == "w4a8" else 2)
                    + self.hidden // FORMATS[self.fmt]
                    + 16
                )
                table, report = T.select_transport_table(
                    probe_ext,
                    group=group,
                    rank=rank,
                    world=world,
                    comm=dev_comm,
                    win=win,
                    base=base,
                    peers=peers,
                    lsa_reachable=[p != 0 for p in peers],
                    gin_available=gin_ok,
                    traffic=T.probe_traffic(
                        world=world,
                        rows=self.num_max_tokens_per_rank,
                        top_k=self.num_topk,
                        hidden=self.hidden,
                        token_row_bytes=token_row,
                    ),
                    report_path=os.environ.get("DG_SM120_TRANSPORT_REPORT"),
                )
                if os.environ.get("DG_SM120_TRANSPORT_RECORD") == "1" and rank == 0:
                    T.record_tuned(
                        self._deployment_key(T, pair_ok, gin_ok), table, report
                    )
            else:
                table = feasible[0]
        elif spec == "tuned":
            key_ = self._deployment_key(T, pair_ok, gin_ok)
            payload = [T.lookup_tuned(key_) if rank == 0 else None]
            dist.broadcast_object_list(
                payload, src=dist.get_global_rank(group, 0), group=group
            )
            cells = None if payload[0] is None else payload[0].get("transport_table")
            table = (
                T.uniform_table(world, T.TRANSPORT_GIN)
                if cells is None
                else T.TransportTable(
                    world,
                    tuple(int(c) for c in cells),
                    f"tuned:{payload[0].get('table_name')}",
                )
            )
        elif spec == "all_gin":
            table = T.uniform_table(world, T.TRANSPORT_GIN)
        elif spec == "all_lsa":
            table = T.uniform_table(world, T.TRANSPORT_LSA)
        elif spec == "lsa_where_reachable":
            table = T.lsa_where_reachable(world, pair_ok)
        else:
            table = T.TransportTable(world, tuple(int(c) for c in spec), "override")
        T.validate_table(table, pair_ok, gin_ok)
        row = table.row(rank)
        mask = sum(
            1 << w for w in range(world) if w != rank and row[w] == T.TRANSPORT_GIN
        )
        ext = _ext(
            self.fmt, gin_type if mask else 0
        )  # without GIN peers the build without the GIN code (faster)
        ext.init_window(
            *key,
            base,
            [0 if mask >> w & 1 else peers[w] for w in range(world)],
            mask,
            dev_comm,
            win,
            contexts,
        )
        self.gin_mask, self.transport_table, self.transport_report = mask, table, report
        self._session = (session, handle)
        dist.barrier(group=group)
        return ext

    def _deployment_key(self, T, pair_ok, gin_ok):
        hosts = [None] * self.world
        dist.all_gather_object(hosts, socket.gethostname(), group=self.group)
        return {
            "fmt": self.fmt,
            "world": self.world,
            "hidden": self.hidden,
            "intermediate": self.intermediate_hidden,
            "experts": self.num_experts,
            "topk": self.num_topk,
            "max_tokens": self.num_max_tokens_per_rank,
            "topology": T.topology_digest(pair_ok, gin_ok, hosts),
        }

    def destroy(self) -> None:
        """Collectively release the non-P2P window before group teardown.

        The buffer for this format cannot be reused afterward.
        """
        session = getattr(self, "_session", None)
        if session is not None:
            torch.accelerator.synchronize()
            session[0].destroy(session[1])
            self._session = None

    def error(self) -> int:
        """Non-zero after a spin wait timed out (peer missing or stuck)."""
        return int(self.ext.counters()[3])


def fp4_mega_moe_sm120(
    y: torch.Tensor,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: Sm120Fp4MegaMoeBuffer,
    global_scales: torch.Tensor | None = None,
    activation_clamp: float | None = None,
    tile_tokens: int = 0,
    stamps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run EP MegaMoE over the buffer's group.

    Input `x` is [T, H] bf16, with T <= num_max_tokens_per_rank. Routing uses
    `topk_idx` [T, K] global expert IDs (-1 skips a route) and `topk_weights`
    [T, K]. The combined output goes to `y` [T, H] bf16. Pass this rank's
    transformed expert weights and, for NVFP4, its packed global scales.

    `tile_tokens` sets tokens per work item (8, 16, 32 or 64). Zero selects an
    empirical default based on expected tokens per local expert, intermediate
    size and group size; re-sweep forced values for a different deployment.
    Every rank in the group must call this function.
    """
    # For each token, active ids must be in range and distinct. -1 masks a route.
    assert x.shape[0] <= sym_buffer.num_max_tokens_per_rank
    assert (global_scales is not None) == (sym_buffer.fmt == "nvfp4")
    sym_buffer.ext.run(
        x.to(torch.bfloat16).contiguous(),
        topk_idx.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        y,
        l1_weights[0],
        l1_weights[1],
        l2_weights[0],
        l2_weights[1],
        global_scales,
        _clamp(activation_clamp),
        tile_tokens,
        stamps,
    )
    return y

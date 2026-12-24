"""Pure Python EP8 layout contract, also embedded in the image adapter."""
EP, NATIVE, EXTRA, BINS, TOPK = 8, 36, 2, 16, 8
EXPERTS = EP * NATIVE
WIDTH = NATIVE + EXTRA
LAYERS = tuple(f"language_model.model.layers.{i}.mlp.experts" for i in range(3, 45))
# W13, W2, their swizzled SF, then alpha1, alpha2, a2, alignment.
SIZES = (4096 * 2048, 4096 * 1024, 4096 * 256, 4096 * 128, 4, 4, 4)
STRIDE = sum(SIZES) + 4


def compile_rows(moves):
    rows = [[e // NATIVE * WIDTH + e % NATIVE] * BINS for e in range(EXPERTS)]
    extras = [[] for _ in range(EP)]
    used = [0] * EXPERTS
    for e, dest, size in moves:
        if not (all(type(x) is int for x in (e, dest, size)) and
                0 <= e < EXPERTS and 0 <= dest < EP and dest != e // NATIVE
                and 0 < size < BINS - used[e] and e not in extras[dest]
                and len(extras[dest]) < EXTRA):
            raise ValueError(f"invalid replica {e}, {dest}, {size}")
        code = dest * WIDTH + NATIVE + len(extras[dest])
        rows[e][used[e]:used[e] + size] = [code] * size
        used[e] += size
        extras[dest].append(e)
    return rows, extras


def validate(plan):
    if plan['version'] != 1 or set(plan['layers']) != set(LAYERS):
        raise ValueError('expected v1, exactly target layers 3..44')
    totals = [0] * EP
    for moves in plan['layers'].values():
        _, copies = compile_rows(moves)
        totals = [a + len(b) for a, b in zip(totals, copies)]
    if not 0 < max(totals) <= plan['cap'] <= 84:
        raise ValueError('invalid rank budget')
    return totals


def local_map(rows, rank):
    return [code % WIDTH if code // WIDTH == rank else 255
            for row in rows for code in row]


def bucket(row, expert):
    x = (row * 0x9E3779B1 + expert * 0x85EBCA77) & 0xffffffff
    x ^= x >> 16
    return ((x * 0x7FEB352D) & 0xffffffff) >> 28

PLAN = {'version': 1, 'cap': 12, 'budget': 80, 'hist_sha256': {'swe': '32103a67b3b9ac83f61d52afdd97636edbb71630bc2dc119fa8bc14df85a9af0', 'zh': '33166d3e3404c6ae8f8820faa22892a4a42b010fc50af876e9827d4cd991d097', 'en': 'f5697db173e5ff1ba0586e42e84ffa0f1bbb8027b30f2ce22e4c3f995941c101', 'write': '1595fd7d6735f072692e4d3e8765243c4247af1428725cc748349fa23e1ae296', 'math': '2124108b1dc5cedfae1b5ad1c370d611151c8e64f8014f6a5e45a283caeec86b'}, 'weights': {'swe': 0.45, 'zh': 0.3, 'en': 0.1, 'write': 0.05, 'math': 0.1}, 'layers': {'language_model.model.layers.3.mlp.experts': [], 'language_model.model.layers.4.mlp.experts': [], 'language_model.model.layers.5.mlp.experts': [], 'language_model.model.layers.6.mlp.experts': [], 'language_model.model.layers.7.mlp.experts': [], 'language_model.model.layers.8.mlp.experts': [[103, 6, 12]], 'language_model.model.layers.9.mlp.experts': [[48, 0, 12]], 'language_model.model.layers.10.mlp.experts': [[122, 2, 12]], 'language_model.model.layers.11.mlp.experts': [[219, 5, 8]], 'language_model.model.layers.12.mlp.experts': [[124, 2, 12], [213, 1, 12]], 'language_model.model.layers.13.mlp.experts': [[13, 6, 10], [254, 3, 11]], 'language_model.model.layers.14.mlp.experts': [], 'language_model.model.layers.15.mlp.experts': [[215, 3, 12], [28, 2, 11], [66, 0, 12]], 'language_model.model.layers.16.mlp.experts': [[277, 0, 12], [219, 0, 12], [244, 3, 12], [90, 3, 12]], 'language_model.model.layers.17.mlp.experts': [[228, 7, 12]], 'language_model.model.layers.18.mlp.experts': [[221, 2, 12], [226, 7, 12]], 'language_model.model.layers.19.mlp.experts': [[278, 3, 12], [265, 6, 12], [229, 0, 12]], 'language_model.model.layers.20.mlp.experts': [], 'language_model.model.layers.21.mlp.experts': [[171, 2, 12]], 'language_model.model.layers.22.mlp.experts': [[148, 2, 12], [178, 1, 12], [149, 0, 12], [176, 7, 12], [215, 6, 12], [161, 0, 12]], 'language_model.model.layers.23.mlp.experts': [[59, 0, 12], [67, 4, 12], [208, 4, 12], [71, 6, 12]], 'language_model.model.layers.24.mlp.experts': [[68, 3, 12]], 'language_model.model.layers.25.mlp.experts': [[280, 2, 12], [260, 1, 12]], 'language_model.model.layers.26.mlp.experts': [[239, 3, 12], [70, 0, 12]], 'language_model.model.layers.27.mlp.experts': [[209, 4, 12], [227, 4, 12], [74, 3, 12], [205, 2, 12], [246, 5, 12], [254, 2, 12], [219, 1, 12]], 'language_model.model.layers.28.mlp.experts': [], 'language_model.model.layers.29.mlp.experts': [[243, 7, 12], [227, 5, 9]], 'language_model.model.layers.30.mlp.experts': [[64, 0, 12], [57, 5, 12]], 'language_model.model.layers.31.mlp.experts': [[101, 1, 11], [149, 6, 12]], 'language_model.model.layers.32.mlp.experts': [[39, 5, 12], [57, 7, 12], [9, 7, 10], [93, 3, 12]], 'language_model.model.layers.33.mlp.experts': [[149, 1, 12], [260, 4, 12]], 'language_model.model.layers.34.mlp.experts': [[127, 7, 12], [84, 4, 12]], 'language_model.model.layers.35.mlp.experts': [[128, 4, 12]], 'language_model.model.layers.36.mlp.experts': [[176, 7, 11]], 'language_model.model.layers.37.mlp.experts': [[201, 2, 12]], 'language_model.model.layers.38.mlp.experts': [[116, 4, 12], [133, 5, 12], [143, 0, 12]], 'language_model.model.layers.39.mlp.experts': [[132, 7, 12]], 'language_model.model.layers.40.mlp.experts': [[5, 1, 12]], 'language_model.model.layers.41.mlp.experts': [[26, 4, 12], [206, 2, 12], [144, 7, 12], [7, 6, 12], [189, 1, 9], [20, 5, 12]], 'language_model.model.layers.42.mlp.experts': [[202, 7, 12], [200, 4, 10], [234, 7, 12]], 'language_model.model.layers.43.mlp.experts': [[249, 3, 12], [284, 6, 12]], 'language_model.model.layers.44.mlp.experts': [[255, 6, 12], [40, 2, 9], [82, 4, 12]]}}
MIN_ROWS = 384
# Appended after layout.py + embedded PLAN, BUILD_ID, MIN_ROWS by deploy.py.
import ctypes as ct
import os

_STORAGE = {}


def check_peers(peers):
    if len(peers) != EP or any(r != i or err or tag != peers[0][1]
                               for i, (r, tag, err) in enumerate(peers)):
        raise RuntimeError(f'GLM replica initialization mismatch: {peers}')


def packed_sources(torch, ex, layer):
    dev = layer.w13_weight.device
    fields = (layer.w13_weight, layer.w2_weight, ex.w1_scale, ex.w2_scale,
              ex.g1_alphas, ex.g2_alphas, ex._local_a2)
    for i, (t, size) in enumerate(zip(fields, SIZES)):
        types = ((torch.uint8, torch.int8) if i < 2 else
                 (torch.float8_e4m3fn,) if i < 4 else (torch.float32,))
        if (t.device != dev or not t.is_contiguous() or t.dtype not in types
                or t.numel() * t.element_size() != NATIVE * size):
            raise ValueError(f'invalid packed field {i}')
    a1 = ex.a1_gscale.reshape(-1)
    if (a1.numel() not in (1, NATIVE) or a1.dtype != torch.float32 or a1.device != dev
            or not torch.equal(a1, a1[:1].expand_as(a1))):
        raise ValueError('nonuniform a1')
    cal = torch.cat([v.reshape(-1) for v in (*fields[4:], a1)])
    if not bool((torch.isfinite(cal) & (cal > 0)).all()):
        raise ValueError('invalid calibration')
    return tuple(t.reshape(NATIVE, -1).view(torch.uint8) for t in fields), a1[0].item()


def pack(buf, fields, local):
    offset = 0
    for field, size in zip(fields, SIZES):
        buf[offset:offset + size].copy_(field[local])
        offset += size
    buf[offset:].zero_()


def load_fn():
    fn = ct.CDLL('/opt/glm53-c300/replica_sm120.so').run_replica_v1
    fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int,
                   ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def bind(ex, layer):
    # Called once, after native in-place alpha fusion and _setup_local.
    if os.getenv('GLM53_C300_ROLE') != 'd' or ex.ep_size != EP:
        return
    import torch
    from vllm.distributed import get_ep_group
    ep = get_ep_group()
    rank, key, dev = ex.ep_rank, layer.layer_name, layer.w13_weight.device
    enabled = os.getenv('GLM_EP8_REPLICAS', '0')
    mode = os.getenv('GLM_MOELAB', 'off')
    wide = ()
    a1 = err = None
    try:
        if enabled not in ('0', '1') or ep.world_size != EP or ep.rank_in_group != rank:
            raise ValueError('expected EP8 linear ranks and flag 0/1')
        if mode != 'off':
            from vllm.model_executor.layers.fused_moe.glm53_moelab import functions
            if enabled != '1':
                raise ValueError('moelab requires bands replicas')
            functions(mode)
            if mode == 'packet_plan':
                from vllm.model_executor.layers.fused_moe.glm53_moelab import wide_rows, wide_functions
                wide = wide_rows()
                if wide:
                    wide_functions()
        if enabled == '1':
            if (not hasattr(ex, '_local64') or getattr(ex, '_glm53_nvfp4_small', None)
                    is not None or os.getenv('VLLM_GLM53_NVFP4_FUSED_MOE') == '1'
                    or os.getenv('GLM_BALANCE') == '1' or key not in LAYERS
                    or dev in _STORAGE and key in _STORAGE[dev]['bound']):
                raise ValueError('requires fresh D local SM120, no alternate MoE or reload')
            fields, a1 = packed_sources(torch, ex, layer)
            fn = load_fn()
    except Exception as exc:
        err = repr(exc)
    # Even flag=0 participates: mixed opt-in must fail before any broadcasts.
    tag = (BUILD_ID, enabled, key, a1, mode, wide, '544448c8ac477e938f290a2000e30f7b79fb27fd7a206928af3fc559a25b4179', '42c7f3e3536a47588cb8fefff007f0a3fcbadc3040eaf274d1d69ebd7d9a3734')
    store = getattr(ep, 'tcp_store_group', None)
    if store is None:
        peers = [None] * ep.world_size
        torch.distributed.all_gather_object(peers, (rank, tag, err), group=ep.cpu_group)
    else:
        peers = store.all_gather_obj((rank, tag, err))
    check_peers(peers)
    if enabled == '0':
        return
    if mode != 'off':
        ex.quant_config._moelab = mode
        if rank == 0:
            print('GLM_MOELAB', key, mode, tag[-1][:12], 'wide', wide, flush=True)
    moves = PLAN['layers'][key]
    if dev not in _STORAGE:
        total = validate(PLAN)[rank]
        alloc = lambda *shape: torch.empty(shape, device=dev, dtype=torch.uint8)
        _STORAGE[dev] = dict(bank=alloc(max(1, total), STRIDE), used=0, bound=set(),
                             chosen=alloc(896 * TOPK), jobs=alloc((1+WIDTH+112)*16))
    state = _STORAGE[dev]
    state['bound'].add(key)
    if not moves:
        return
    rows, copies = compile_rows(moves)
    lut = torch.tensor(local_map(rows, rank), device=dev, dtype=torch.uint8)
    start = state['used']
    state['used'] += len(copies[rank])
    bank = state['bank'][start:state['used']] if copies[rank] else state['bank'][:1]
    # One 13.5 MiB staging slot, identical order on every EP member.
    buf = torch.empty(STRIDE, device=dev, dtype=torch.uint8)
    for e in sorted({e for e, _, _ in moves}):
        owner, local = divmod(e, NATIVE)
        if owner == rank:
            pack(buf, fields, local)
        buf = ep.broadcast(buf, src=owner)
        if e in copies[rank]:
            target = bank[copies[rank].index(e)]
            target.copy_(buf)
            if not torch.equal(target, buf):
                raise RuntimeError('replica copy mismatch')
    ex._replica = (fn, lut, bank, state['chosen'], state['jobs'], MIN_ROWS)
    if rank == 0:
        print('GLM_EP8_REPLICA', key, len(moves), BUILD_ID[:12], flush=True)

BUILD_ID = '258365028df3a7a8fdeb16eb2f57836462b1c5833d935afd734919f7ab53ca4c'

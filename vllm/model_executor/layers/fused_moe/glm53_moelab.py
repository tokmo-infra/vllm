"""D-only SM120 experiment. No device scalar reads or replay-time policy changes."""
import ctypes as ct
from functools import lru_cache

import torch

MODES = ('off', 'linear', 'packet', 'linear_plan', 'packet_plan',
         'linear_split', 'packet_split', 'linear_plan_split', 'packet_plan_split')
ROW = 2368


@lru_cache(None)
def functions(mode):
    if mode not in MODES[1:]:
        raise ValueError(mode)
    layout = mode.split('_')[0]
    lib = ct.CDLL('/opt/moelab/' + layout + '.so')
    p, i = ct.c_void_p, ct.c_int
    pack, native, replica = lib.pack_ep8, lib.ml_local, lib.ml_replica
    pack.argtypes = [p, p, p, p, p, i, p]
    native.argtypes = [ct.POINTER(p), i, i, i, p]
    replica.argtypes = [ct.POINTER(p), i, i, i, i, p]
    for fn in (pack, native, replica):
        fn.restype = i
    return pack, native, replica


def full(sizes):
    # Never choose the collective from the local extent alone.
    return len(sizes) == 8 and sizes[0] in (80, 96) and all(n == sizes[0] for n in sizes)


def fields(packet):
    # All four views retain the same receive allocation. Mark linear scales
    # with a private 3-D layout; never pass this tag to a generic FI fallback.
    return (packet[:, :2048], packet[:, 2048:2304].view(-1, 64, 4), None,
            packet[:, 2304:2336].view(torch.int32), packet[:, 2336:].view(torch.float32))


def gather(mode, x, sf, ids, prob, group, sizes):
    n = sizes[group.rank_in_group]
    if (not full(sizes) or not x.is_cuda or x.shape != (n, 2048)
            or x.dtype != torch.uint8 or sf.shape != (n, 256) or sf.element_size() != 1
            or ids.shape != (n, 8) or ids.dtype not in (torch.int32, torch.int64)
            or prob.shape != (n, 8) or prob.dtype != torch.float32):
        raise RuntimeError('unexpected EP8 inputs')
    if any(a.device != x.device or not a.is_contiguous() or a.data_ptr() % 16
           for a in (x, sf, ids, prob)):
        raise RuntimeError('unaligned or noncontiguous EP8 inputs')
    if mode.startswith('linear'):
        x, prob, ids, sf = group.all_gatherv([x, prob, ids, sf], dim=0, sizes=sizes)
        return x, sf.view(torch.uint8).view(-1, 64, 4), None, ids.to(torch.int32), prob
    # Same conversion as _local_apply, moved before transport. Valid routing
    # values are -1 or [0,287]; the ABI seen by plan is always int32.
    ids = ids.to(torch.int32)
    packet = x.new_empty((n, ROW))
    rc = functions(mode)[0](x.data_ptr(), sf.data_ptr(), ids.data_ptr(), prob.data_ptr(),
                            packet.data_ptr(), n, torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f'pack_ep8: {rc}')
    # Preserve batched allocation: the symmetric single-tensor overload
    # clones its scratch output. A length-one list still issues only one AG.
    received, = group.all_gatherv([packet], dim=0, sizes=sizes)
    return fields(received)


def prepare(pf, mode, x, scales, ids, prob):
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.v1.worker.ubatching import dbo_enabled
    ep = get_ep_group()
    mgr = ep.device_communicator.all2all_manager
    if (type(mgr) is not AgRsAll2AllManager or pf.is_sequence_parallel or dbo_enabled()
            or pf._lora_context is not None or mgr.dp_world_size != 8):
        raise RuntimeError('requires bands D TP1 DP8 EP8 without LoRA or DBO')
    group = mgr._get_comm_group(False)
    sizes = mgr._get_sizes(x.shape[0], group)
    if not full(sizes) and not wide_full(mode, sizes):
        return None
    if (group.world_size != 8 or group.rank_in_group != ep.rank_in_group
            or scales is None or len(scales) != 1):
        raise RuntimeError('EP8 rank or scale mismatch')
    if sizes[0] > 96:
        return wide_gather(mode, x, scales[0], ids, prob, group, sizes)
    return gather(mode, x, scales[0], ids, prob, group, sizes)


def check(mode, x, sf, ids, prob):
    m = x.shape[0]
    stride = ((ROW, ROW, ROW//4, ROW//4) if mode.startswith('packet')
              else (2048, 256, 8, 8))
    if (m not in (640, 768) or x.dtype != torch.uint8 or sf.dtype != torch.uint8
            or sf.shape != (m, 64, 4) or ids.dtype != torch.int32
            or (x.stride(), sf.stride(), ids.stride(), prob.stride()) != (
                (stride[0], 1), (stride[1], 4, 1), (stride[2], 1), (stride[3], 1))):
        raise RuntimeError('wrong direct input layout')
    mask = 15 | (16 if '_split' in mode else 0) | (32 if '_plan' in mode else 0)
    return functions(mode)[1], functions(mode)[2], mask


# Appended to the pinned glm53_moelab module (ct, torch, lru_cache, fields, ROW).
WIDE = (100, 104, 108, 112)


@lru_cache(None)
def wide_rows():
    import os
    raw = os.getenv('GLM_MOE_WIDE_ROWS', '').strip()
    if raw in ('', 'off'):
        return ()
    parts = [s.strip() for s in raw.split(',')]
    if any(p not in ('100', '104', '108', '112') for p in parts):
        raise ValueError('GLM_MOE_WIDE_ROWS: expected off or subset of 100,104,108,112')
    return tuple(sorted(set(map(int, parts))))


def wide_full(mode, sizes):
    return (mode == 'packet_plan' and len(sizes) == 8 and sizes[0] in wide_rows()
            and all(type(n) is int and n == sizes[0] for n in sizes))


@lru_cache(None)
def wide_functions():
    lib = ct.CDLL('/opt/wide-moe/wide.so')
    p, i = ct.c_void_p, ct.c_int
    pack, native, replica = lib.wide_pack, lib.wide_local, lib.wide_replica
    pack.argtypes = [p, p, p, p, p, i, i, p]
    native.argtypes = [ct.POINTER(p), i, i, i, p]
    replica.argtypes = [ct.POINTER(p), i, i, i, i, p]
    for fn in (pack, native, replica):
        fn.restype = i
    return pack, native, replica


def wide_gather(mode, x, sf, ids, prob, group, sizes):
    if not wide_full(mode, sizes):
        raise RuntimeError('not an enabled uniform wide batch')
    n = sizes[0]
    if (not x.is_cuda or x.shape != (n, 2048) or x.dtype != torch.uint8
            or sf.shape != (n, 256) or sf.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or ids.shape != (n, 8) or ids.dtype not in (torch.int32, torch.int64)
            or prob.shape != (n, 8) or prob.dtype != torch.float32
            or any(a.device != x.device or not a.is_contiguous() or a.data_ptr() % 16
                   for a in (x, sf, ids, prob))):
        raise RuntimeError('wide EP8 pack input contract')
    packet = x.new_empty((n, ROW))
    rc = wide_functions()[0](x.data_ptr(), sf.data_ptr(), ids.data_ptr(), prob.data_ptr(),
                             packet.data_ptr(), n, ids.element_size(),
                             torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f'wide_pack: {rc}')
    received, = group.all_gatherv([packet], dim=0, sizes=sizes)
    if (received.shape != (n*8, ROW) or received.dtype != torch.uint8
            or received.device != x.device or not received.is_contiguous()):
        raise RuntimeError('bad EP8 packet')
    return fields(received)


def wide_check(ex, mode, x, sf, ids, prob):
    m = x.shape[0]
    if (mode != 'packet_plan' or m % 8 or m//8 not in wide_rows() or not x.is_cuda
            or x.shape != (m, 2048) or x.dtype != torch.uint8
            or sf.shape != (m, 64, 4) or sf.dtype != torch.uint8
            or ids.shape != (m, 8) or ids.dtype != torch.int32
            or prob.shape != (m, 8) or prob.dtype != torch.float32
            or (x.stride(), sf.stride(), ids.stride(), prob.stride()) != (
                (ROW, 1), (ROW, 4, 1), (ROW//4, 1), (ROW//4, 1))
            or any(a.device != x.device or a.data_ptr() != x.data_ptr() + offset
                   for a, offset in ((sf, 2048), (ids, 2304), (prob, 2336)))):
        raise RuntimeError('wrong wide direct layout')
    # No device reads. Buffers are byte tensors allocated by the pinned adapter.
    pairs = m*8
    ws = ex._local64[1]
    needs = [m*256, pairs*4, (1+36+pairs//64)*16, pairs*1024, pairs*128, pairs*8192]
    if len(ws) != len(needs):
        raise RuntimeError('unexpected local ABI')
    buffers = list(zip(ws, needs))
    rep = getattr(ex, '_replica', None)
    if rep is not None:
        _, lut, bank, chosen, jobs, minimum = rep
        if m < minimum:
            raise RuntimeError('wide replica threshold mismatch')
        buffers.extend(((lut, 288*16), (bank, 14155792), (chosen, pairs),
                        (jobs, (1+38+pairs//64)*16)))
    if any(v.dtype != torch.uint8 or v.numel() < need or v.device != x.device
           or not v.is_contiguous() or v.data_ptr() % 16 for v, need in buffers):
        raise RuntimeError('invalid wide workspace')
    _, native, replica = wide_functions()
    return native, replica, 47

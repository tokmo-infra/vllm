"""SM120 candidate consumer; keep all columns of the existing top-k contract."""
import ctypes as ct
from pathlib import Path
import torch

_ptr = ct.c_void_p
_run = ct.CDLL(str(Path(__file__).with_name('ds1214_selected.so'))).launch
_run.argtypes = [_ptr]*7 + [ct.c_int]*5 + [_ptr]
_first = True


def score_selected(q, kv, weights, lens, table, ids, width):
    global _first
    if _first:
        _first = False
        from vllm.logger import init_logger
        init_logger(__name__).info('R1 sparse consumer active, rows=%d', q.shape[0])
    out = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    status = _run(q.data_ptr(), kv.data_ptr(), weights.data_ptr(), lens.data_ptr(),
                  table.data_ptr(), ids.data_ptr(), out.data_ptr(), q.shape[0],
                  width, table.stride(0), kv.stride(0), ids.shape[1],
                  torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f'R1 consumer launch: CUDA {status}')
    return out


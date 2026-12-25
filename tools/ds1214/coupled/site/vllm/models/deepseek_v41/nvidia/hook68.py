import ctypes as ct,torch
from functools import lru_cache
active=False
hits=0
misses=set()
@lru_cache(None)
def lib():
 d=ct.CDLL('/lab/att68.so');d.go.argtypes=[ct.c_int]+[ct.c_void_p]*10+[ct.c_int]*4+[ct.c_size_t]*2+[ct.c_float,ct.c_void_p];return d

def call(q,a,ia,b,ib,out,sinks,la,lb,scale):
 global hits
 if not active or b is None:return False
 data=(q,a,ia,b,ib,out,sinks,la,lb)
 def cache(v):
  return v.dtype in (torch.uint8,torch.float8_e4m3fn) and v.ndim==4 and v.shape[2:]==(1,584) and v.shape[1] in (16,32,64,128,256) and v.stride(-1)==1 and v.stride(1)==584 and v.stride(0)>=v.shape[1]*584
 def vec(x,num):return x.numel()==num and x.dtype==torch.int32 and x.is_contiguous()
 if not (all(t is not None and t.device==q.device and t.is_cuda for t in data)
   and q.shape==out.shape==(80,64,512) and q.dtype==out.dtype==torch.bfloat16
   and q.is_contiguous() and out.is_contiguous() and cache(a) and cache(b)
   and sinks.dtype==torch.float32 and sinks.numel()==64 and sinks.is_contiguous()
   and vec(la,80) and vec(lb,80) and vec(ia,80*128) and vec(ib,80*512)):
  sig=repr([(tuple(t.shape),t.dtype,t.stride()) if t is not None else None for t in data])
  if sig not in misses:print('D17 skip68',sig,flush=True);misses.add(sig)
  return False
 lse=torch.empty((80,64),dtype=torch.float32,device=q.device)
 rc=lib().go(10,*[t.data_ptr() for t in (q,a,ia,b,ib,out,lse,sinks,la,lb)],80,512,a.shape[1],b.shape[1],a.stride(0),b.stride(0),float(scale),torch.cuda.current_stream(q.device).cuda_stream)
 if rc:raise RuntimeError(f'lab68 launch failed {rc}')
 hits+=1;return True


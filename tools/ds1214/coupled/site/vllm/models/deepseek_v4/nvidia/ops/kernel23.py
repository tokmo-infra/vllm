# Isolated D17 SM120: unchanged BF16 activations, E4M3 x 32x32 E8M0 scales.
import torch, triton, triton.language as tl

@triton.jit
def apply(X,W,S,O,M,B:tl.constexpr,K:tl.constexpr,N:tl.constexpr,PACK:tl.constexpr):
 g=tl.program_id(1);n=tl.program_id(0)*B+tl.arange(0,B);m=tl.program_id(2)*N+tl.arange(0,N)
 acc=tl.full((N,B),0.,tl.float32)
 for i in range(4096//K):
  k=i*K+tl.arange(0,K)
  x=tl.load(X+g*4096*M+m[:,None]*4096+k[None,:],mask=m[:,None]<M,other=0.)
  w=tl.load(W+g*4194304+n[:,None]*4096+k[None,:])
  if PACK:
   e=tl.load(S+g*4096+(n[:,None]//32)*128+(k[None,:]//32)).to(tl.int32)
   scale=(e<<23).to(tl.float32,bitcast=True)
   w=(w.to(tl.float32)*scale).to(tl.bfloat16)
  acc=tl.dot(x,tl.trans(w),acc)
 tl.store(O+g*1024+m[:,None]*8192+n[None,:],acc.to(tl.bfloat16),mask=m[:,None]<M)

@triton.jit
def unpack23(W,S,Y):
    i=tl.program_id(0)*1024 + tl.arange(0,1024)
    e=tl.load(S+(i//131072)*128+(i%4096)//32).to(tl.int32)
    tl.store(Y+i, (tl.load(W+i).to(tl.float32)*(e<<23).to(tl.float32,bitcast=True)).to(tl.bfloat16))

def full23(w,s):
    bf=torch.empty((8,1024,4096),device=w.device,dtype=torch.bfloat16)
    unpack23[(32768,)](w,s,bf)
    return bf


# Astra15: a single CTA owns all 80 rows for a group and a stripe of columns.
# (BN, BK, warps, stages). No in-service tuning. '0' = original graph only.
import os

CONFIG15 = {
    'n64': (64, 64, 4, 3),
    'n32': (32, 64, 4, 3),
    'n64w8': (64, 64, 8, 3),
    'n32k128': (32, 128, 4, 2),
}
choice15 = os.getenv('D17_ASTRA15_WO', '0')
active15 = False
calls15 = 0


@triton.jit
def _wo80(X, W, S, Z, BN: tl.constexpr, BK: tl.constexpr):
    # X storage [8,80,4096], Z storage [80,8,1024]. All extents exact.
    g = tl.program_id(1)
    col = g * 1024 + tl.program_id(0) * BN + tl.arange(0, BN)
    r = tl.arange(0, 64)
    t = 64 + tl.arange(0, 16)
    a = tl.full((64, BN), 0., tl.float32)
    b = tl.full((16, BN), 0., tl.float32)
    for i in range(4096 // BK):
        k = i * BK + tl.arange(0, BK)
        w = tl.load(W + col[:, None] * 4096 + k[None, :])
        e = tl.load(S + (col[:, None] // 32) * 128 + k[None, :] // 32)
        scale = (e.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        wt = tl.trans((w.to(tl.float32) * scale).to(tl.bfloat16))
        x0 = tl.load(X + (g * 80 + r[:, None]) * 4096 + k[None, :])
        x1 = tl.load(X + (g * 80 + t[:, None]) * 4096 + k[None, :])
        a = tl.dot(x0, wt, a)
        b = tl.dot(x1, wt, b)
    tl.store(Z + r[:, None] * 8192 + col[None, :], a.to(tl.bfloat16))
    tl.store(Z + t[:, None] * 8192 + col[None, :], b.to(tl.bfloat16))


def _launch15(x, w, s, z):
    n, k, warps, stages = CONFIG15[choice15]
    _wo80[(1024 // n, 8)](x, w, s, z, n, k, num_warps=warps, num_stages=stages)


def warm15(device):
    # Called once outside torch.cuda.graph, even if descs_to_warm skips M80.
    if choice15 == '0' or torch.cuda.get_device_capability(device) != (12, 0):
        return False
    if choice15 not in CONFIG15:
        raise ValueError(f'unknown D17_ASTRA15_WO={choice15}')
    x = torch.empty((8, 80, 4096), dtype=torch.bfloat16, device=device)
    w = torch.empty((8192, 4096), dtype=torch.float8_e4m3fn, device=device)
    s = torch.empty((256, 128), dtype=torch.uint8, device=device)
    z = torch.empty((80, 8, 1024), dtype=torch.bfloat16, device=device)
    _launch15(x.transpose(0, 1), w, s, z)
    return True


def _fits15(x, w, s, z):
    # em23 validated scale blocks and exponent range once at load time.
    return (x.is_cuda and x.device == w.device == s.device == z.device
            and x.shape == (80, 8, 4096) and x.dtype == torch.bfloat16
            and x.transpose(0, 1).is_contiguous()
            and w.shape == (8192, 4096) and w.dtype == torch.float8_e4m3fn
            and s.shape == (256, 128) and s.dtype == torch.uint8
            and z.shape == (80, 8, 1024) and z.dtype == torch.bfloat16
            and w.is_contiguous() and s.is_contiguous() and z.is_contiguous())

_seen23=set()
_reference=False
_reference_count=0
def project23(x,w,s,z):
    global calls15
    if active15 and choice15 in CONFIG15 and not _reference and _fits15(x, w, s, z):
        _launch15(x, w, s, z)
        calls15 += 1
        return
    m=x.shape[0]
    if not torch.compiler.is_compiling() and m in (5,10,15,20,160) and m not in _seen23:
        _seen23.add(m)
        print(f"D17 wo24 rows={m} stride={x.stride()} fused={x.transpose(0,1).is_contiguous() and x.dtype==torch.bfloat16}",flush=True)
    global _reference_count
    if _reference: _reference_count+=1
    if not _reference and 0<m<=160 and x.transpose(0,1).is_contiguous() and x.dtype==torch.bfloat16:
        b,k,n,warps=(32,256,16,4) if m<=16 else ((32,128,32,2) if m<=32 else (64,128,32,4))
        apply[(1024//b,8,(m+n-1)//n)](x,w,s,z,m,b,k,n,True,num_warps=warps,num_stages=3)
    else:
        bf=full23(w,s)
        torch.bmm(x.transpose(0,1),bf.transpose(1,2),out=z.transpose(0,1))



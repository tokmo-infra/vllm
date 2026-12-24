// SPDX-License-Identifier: Apache-2.0
// Compute-only adapter for the GLM NVFP4 fork of FlashInfer MegaMoE.
// This TU instantiates only local kernels; no symmetric memory or EP protocol.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "flashinfer/megamoe/sm120_nvfp4_mega_moe.cuh"

// Separate 21-pointer ABI. Four captured kernels; native fallback stays intact.
#ifndef MOE3_UP_WARPS
#define MOE3_UP_WARPS 4
#endif
#ifndef MOE3_DOWN_WARPS
#define MOE3_DOWN_WARPS 8
#endif
#ifndef MOE3_ORDER
#define MOE3_ORDER 1
#endif
#ifndef MOE3_BALANCE
#define MOE3_BALANCE 1
#endif
namespace ml_packet_glm_replica {
namespace fi = flashinfer::megamoe::sm120_nvfp4;
using BF = __nv_bfloat16;
constexpr int H=4096, I=2048, E=38, R=8, M=64, Threads=256;
static_assert(fi::kNbPerWarp == 1 && fi::kRowsPerItem == 128 && fi::kTile == 8);

struct Args {
  const uint8_t *x;
  const uint32_t *xsf;
  const int *ids;
  const float *prob;
  const uint8_t *w13;
  const uint32_t *s13;
  const float *alpha1;
  const uint8_t *w2;
  const uint32_t *s2;
  const float *alpha2, *a2;
  uint32_t *linear;
  int *slots;
  int4 *jobs;
  uint8_t *mid, *msf;
  BF *partial, *out;
  const uint8_t *lut, *bank;
  uint8_t *chosen;
};
// SPDX-License-Identifier: Apache-2.0
// Included inside glm_replica; the same selectors also run in the CPU ABI test.
constexpr int Native=36, Bins=16, Experts=288;
constexpr int W13Bytes=4096*2048, W2Bytes=4096*1024;
constexpr int S13Bytes=4096*256, S2Bytes=4096*128;
constexpr int Cal=W13Bytes+W2Bytes+S13Bytes+S2Bytes, Stride=Cal+16;
static_assert(E==38 && sizeof(Args)==21*sizeof(void*));

__device__ __forceinline__ int selected(const uint8_t *lut, unsigned row, int e) {
  if (unsigned(e)>=Experts) return 255;
  unsigned x=row*0x9e3779b1u+unsigned(e)*0x85ebca77u;
  x^=x>>16;
  return lut[e*Bins+((x*0x7feb352du)>>28)];
}

struct Expert {
  const uint8_t *w;
  const uint32_t *sf;
  float alpha, a2;
};

template<bool Down>
__device__ __forceinline__ Expert get_expert(const Args &a, int e) {
  if (e<Native) {
    return {(Down?a.w2:a.w13)+e*(Down?W2Bytes:W13Bytes),
            (Down?a.s2:a.s13)+e*(Down?S2Bytes:S13Bytes)/4,
            (Down?a.alpha2:a.alpha1)[e], Down?0.f:a.a2[e]};
  }
  const uint8_t *p=a.bank+(e-Native)*Stride;
  const float *g=reinterpret_cast<const float*>(p+Cal);
  return {p+(Down?W13Bytes:0),
          reinterpret_cast<const uint32_t*>(p+W13Bytes+W2Bytes+(Down?S13Bytes:0)),
          g[Down?1:0], Down?0.f:g[2]};
}

constexpr int Up=MOE3_UP_WARPS, Dn=MOE3_DOWN_WARPS;
static_assert((Up==2 || Up==4 || Up==8) && (Dn==2 || Dn==4 || Dn==8));
template<bool Down> constexpr int Warps = Down ? Dn : Up;
template<bool Down> constexpr int Pitch = (Down ? 16 : 8)*Warps<Down> + 4;


// jobs[0] = (#tiles, #local pairs, 0, 0); jobs[1:] = (expert, offset, rows, 0).
// All ranks' global top-8 IDs are input, but no non-local slot gets a GEMM.
template<int Team>
__global__ void plan(Args a, int T, int row_base) {
  int tid=threadIdx.x;
  __shared__ uint8_t cache[Team>256 ? 768*R : 1];
  __shared__ int counts[E], starts[E];
  if (tid<E) counts[tid]=0;
  __syncthreads();
  for (int i=tid; i<T*R; i+=Team) {
    int e=selected(a.lut, row_base+i/R, a.ids[(i/R)*592+i%R]);
    a.chosen[i]=uint8_t(e);
    if constexpr (Team>256) cache[i]=uint8_t(e);
    if (unsigned(e)<E) atomicAdd(&counts[e],1);
  }
  __syncthreads();
  // The E+1 lanes compute independent exclusive prefixes. No host count,
  // global sort or additional workspace. Keep one expert's tiles adjacent.
  if (tid<=E) {
    int e=tid, n=(e<E ? counts[e] : -1);
    int off=0, pos=0;
#pragma unroll
    for (int p=0;p<E;p++) {
      int np=counts[p];
      bool before=MOE3_ORDER ? (np>n || (np==n && p<e)) : p<e;
      if (before) {
        off+=np;
        pos+=(np+M-1)/M;
      }
    }
    if (e==E) {
      a.jobs[0]=make_int4(pos,off,0,0);
    } else {
      starts[e]=off;
      int nt=(n+M-1)/M;
      // Evenly divide *octets*, never individual rows: J64 and total MMA
      // work are unchanged. E.g. 65 -> 40+25 rather than 64+1.
      int groups=(n+7)/8;
      int per=8, extra=0;
      if (MOE3_BALANCE && nt>1) {
        per=groups/nt;
        extra=groups-per*nt;
      }
      int used=0;
      for (int j=0;j<nt;j++) {
        int take=min(n-used,8*(per+(j<extra)));
        a.jobs[1+pos+j]=make_int4(e,off+used,take,0);
        used+=take;
      }
    }
  }
  __syncthreads();
  for (int i=tid;i<T*R;i+=Team) {
    int e=Team>256 ? cache[i] : a.chosen[i];
    if (unsigned(e)<E) a.slots[atomicAdd(&starts[e],1)]=i;
  }
}

// Reuse the image's register-level swap-AB MMA, native rounding points and
// calibration. NH is per task, uniform within the CTA. No global padding rows.
template<bool Down, int NH>
__device__ __forceinline__ void compute(const Args &a, int4 job, int rb, float *tile) {
  constexpr int W=Warps<Down>;
  constexpr int K=Down ? I : H;
  constexpr int N=Down ? H : 2*I;
  int lane=threadIdx.x%32, warp=threadIdx.x/32, g=lane/4, c=lane%4;
  int e=job.x, start=job.y, count=job.z;
  const uint8_t *xr[NH];
  const uint32_t *xs[NH];
#pragma unroll
  for (int j=0;j<NH;j++) {
    int local=j*8+g;
    int idx=start+(local<count ? local : 0);
    if constexpr (Down) {
      xr[j]=a.mid+idx*(I/2);
      xs[j]=reinterpret_cast<const uint32_t*>(a.msf)+idx*(I/64);
    } else {
      int token=a.slots[idx]/R;
      xr[j]=a.x+token*2368;
      xs[j]=a.xsf+token*592;
    }
  }
  Expert params=get_expert<Down>(a,e);
  const uint8_t *weight=params.w;
  const uint32_t *sf=params.sf;
  float acc[1][NH][4];
  // FC1 [up;gate], already calibrated alphas, no secondary rescale.
  fi::item_gemm<NH>(acc,weight,sf,N/16,rb*W+warp,K,xr,xs,lane,Down?-1:1,1);
  float alpha=params.alpha;
  constexpr int stride=Pitch<Down>;
#pragma unroll
  for (int j=0;j<NH;j++) {
#pragma unroll
    for (int u=0;u<2;u++) {
      float *row=tile+(8*j+2*c+u)*stride;
      if constexpr (Down) {
        row[16*warp+g]=acc[0][j][u]*alpha;
        row[16*warp+g+8]=acc[0][j][u+2]*alpha;
      } else {
        row[8*warp+g]=fi::native_nvfp4_glu(acc[0][j][u],acc[0][j][u+2],alpha,10.f);
      }
    }
  }
  __syncthreads();
  if constexpr (!Down) {
    // Each warp contributes eight GLU columns. W/2 threads per row
    // quantize disjoint groups of 16; 32*W threads still cover 64 rows.
    int r=threadIdx.x/(W/2), group=threadIdx.x%(W/2);
    if (r<count) {
      float vals[16];
#pragma unroll
      for (int i=0;i<16;i++) vals[i]=tile[r*stride+group*16+i];
      uint32_t words[2];
      int col=rb*(W/2)+group;
      a.msf[(start+r)*(I/16)+col]=fi::quant16(vals,params.a2,words);
      reinterpret_cast<uint2*>(a.mid)[(start+r)*(I/16)+col]=make_uint2(words[0],words[1]);
    }
  } else {
    for (int i=threadIdx.x;i<count*(2*W);i+=32*W) {
      int r=i/(2*W), v=i%(2*W), slot=a.slots[start+r];
      const float *p=tile+r*stride+8*v;
      uint4 bits;
      auto *pairs=reinterpret_cast<__nv_bfloat162*>(&bits);
#pragma unroll
      for (int j=0;j<4;j++) pairs[j]=__floats2bfloat162_rn(p[2*j],p[2*j+1]);
      reinterpret_cast<uint4*>(a.partial)[slot*(H/8)+rb*(2*W)+v]=bits;
    }
  }
}

template<bool Down>
__global__ void grouped(Args a) {
  __shared__ float tile[M*Pitch<Down>];
  const int tiles=a.jobs[0].x;
  for (int j=blockIdx.y;j<tiles;j+=gridDim.y) {
    // A barrier is needed only before recycling a tile, not on block exit.
    if (j>=int(gridDim.y)) __syncthreads();
    int4 task=a.jobs[j+1];
    if (task.z<=8) compute<Down,1>(a,task,blockIdx.x,tile);
    else if (task.z<=16) compute<Down,2>(a,task,blockIdx.x,tile);
    else if (task.z<=24) compute<Down,3>(a,task,blockIdx.x,tile);
    else if (task.z<=32) compute<Down,4>(a,task,blockIdx.x,tile);
    else if (task.z<=40) compute<Down,5>(a,task,blockIdx.x,tile);
    else if (task.z<=48) compute<Down,6>(a,task,blockIdx.x,tile);
    else if (task.z<=56) compute<Down,7>(a,task,blockIdx.x,tile);
    else compute<Down,8>(a,task,blockIdx.x,tile);
  }
}


// Do not read stale slots. Combine only local BF16 contributions in the
// original router order, accumulating in FP32. Output is dense [T,4096].
__global__ void combine(Args a) {
  int t=blockIdx.y, v=blockIdx.x*Threads+threadIdx.x;
  float y[8]={};
#pragma unroll
  for (int k=0;k<R;k++) {
    int slot=t*R+k;
    if (a.chosen[slot]<E) {
      uint4 bits=reinterpret_cast<const uint4*>(a.partial)[slot*(H/8)+v];
      auto *pairs=reinterpret_cast<const __nv_bfloat162*>(&bits);
      float s=a.prob[t*592+k];
#pragma unroll
      for (int j=0;j<4;j++) {
        float2 p=__bfloat1622float2(pairs[j]);
        y[2*j]+=s*p.x;
        y[2*j+1]+=s*p.y;
      }
    }
  }
  uint4 bits;
  auto *pairs=reinterpret_cast<__nv_bfloat162*>(&bits);
#pragma unroll
  for (int j=0;j<4;j++) pairs[j]=__floats2bfloat162_rn(y[2*j],y[2*j+1]);
  reinterpret_cast<uint4*>(a.out)[t*(H/8)+v]=bits;
}

// SPDX-License-Identifier: Apache-2.0
// Inside the generated local/replica namespace. Both scans use the original
// immutable job list. A CTA takes a uniform branch and may recycle its tile.
template<bool Down, bool Small>
__global__ void by_size(Args a) {
  __shared__ float tile[(Small ? 32 : M)*Pitch<Down>];
  const int tiles=a.jobs[0].x;
  for (int j=blockIdx.y;j<tiles;j+=gridDim.y) {
    int4 task=a.jobs[j+1];
    if ((task.z<=32)!=Small) continue;
    if (j>=int(gridDim.y)) __syncthreads();
    if constexpr (Small) {
      if (task.z<=8) compute<Down,1>(a,task,blockIdx.x,tile);
      else if (task.z<=16) compute<Down,2>(a,task,blockIdx.x,tile);
      else if (task.z<=24) compute<Down,3>(a,task,blockIdx.x,tile);
      else compute<Down,4>(a,task,blockIdx.x,tile);
    } else {
      if (task.z<=40) compute<Down,5>(a,task,blockIdx.x,tile);
      else if (task.z<=48) compute<Down,6>(a,task,blockIdx.x,tile);
      else if (task.z<=56) compute<Down,7>(a,task,blockIdx.x,tile);
      else compute<Down,8>(a,task,blockIdx.x,tile);
    }
  }
}

template<bool Down>
void launch_jobs(const Args *args, bool split, cudaStream_t stream) {
  constexpr int W=Warps<Down>, X=(Down ? H : 2*I)/(16*W);
  if (split) {
    by_size<Down,false><<<dim3(X,12),32*W,0,stream>>>(*args);
    by_size<Down,true><<<dim3(X,40),32*W,0,stream>>>(*args);
  } else {
    grouped<Down><<<dim3(X,64),32*W,0,stream>>>(*args);
  }
}

extern "C" int ml_replica(const Args *args, int tokens, int rank, int row_base, int mask,
                         cudaStream_t stream) {
  if (!args || tokens<1 || tokens>896 || row_base<0 || row_base>4096-tokens || unsigned(rank)>=8 || unsigned(mask)>63 || (tokens!=640 && tokens!=768))
    return int(cudaErrorInvalidValue);
  if (mask&1) {
    if (mask&32) plan<512><<<1,512,0,stream>>>(*args,tokens,row_base);
    else plan<256><<<1,256,0,stream>>>(*args,tokens,row_base);
  }
  if (mask&2) launch_jobs<false>(args,mask&16,stream);
  if (mask&4) launch_jobs<true>(args,mask&16,stream);
  if (mask&8) combine<<<dim3(H/8/Threads,tokens),Threads,0,stream>>>(*args);
  return int(cudaGetLastError());
}
} // namespace ml_packet_glm_replica

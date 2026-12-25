#include <flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh>
using namespace flashinfer::sparse_mla_sm120;
#include "body67.cuh"
__global__ void __launch_bounds__(BLOCK_THREADS,1) hybrid(const bf16* q,const uint8_t*kv,const int*idx,const uint8_t*ex,const int*ei,bf16*out,float*lse,const float*sink,__grid_constant__ const PrefillColdParams cold,int nfull){
 int b=blockIdx.x;
 if(nfull==150 || nfull==140){
   // 16 5-row requests. Select the two shortest groups and swap with tail groups.
   int lane=threadIdx.x&31;int v=(lane<16 ? cold.extra_topk_length[lane*5+4] : 1<<24)*32+lane;
   int t=v;
   #pragma unroll
   for(int d=8;d>0;d>>=1)t=min(t,__shfl_xor_sync(0xffffffffu,t,d,16));
   int lo=__shfl_sync(0xffffffffu,t,0)&31;t=lane==lo ? 0x70000000:v;
   #pragma unroll
   for(int d=8;d>0;d>>=1)t=min(t,__shfl_xor_sync(0xffffffffu,t,d,16));
   int hi=__shfl_sync(0xffffffffu,t,0)&31;
   if(hi==15)hi=lo;
   bool small=b>=nfull;
   int raw=small ? b+nfull : b;
   int per=small ? 20:10;
   int idx0=raw/per;
   if(nfull==140)idx0=(idx0==14 ? hi : (idx0==hi ? 14:idx0));
   idx0=(idx0==15 ? lo : (idx0==lo ? 15:idx0));
   int slot=idx0*per+raw%per;
   if(small)lab_impl<ModelType::DSV4,QkComputeMode::BF16,64,0,true,0,1>(slot,q,kv,idx,ex,ei,out,lse,sink,cold);
   else lab_impl<ModelType::DSV4,QkComputeMode::BF16,64,0,true,0,2>(slot,q,kv,idx,ex,ei,out,lse,sink,cold);
   return;
 }
 if(b<nfull) lab_impl<ModelType::DSV4,QkComputeMode::BF16,64,0,true,0,2>(b,q,kv,idx,ex,ei,out,lse,sink,cold);
 else lab_impl<ModelType::DSV4,QkComputeMode::BF16,64,0,true,0,1>(b+nfull,q,kv,idx,ex,ei,out,lse,sink,cold);
}
extern "C" int go(int variant, bf16* q,uint8_t*kv,int*idx,uint8_t*ex,int*ei,bf16*out,float*lse,float*sink,int*l,int*el,int n,int k,int p,int ep,size_t ps,size_t eps,float scale,cudaStream_t stream){
 PrefillColdParams cold{scale,n,ps,eps,64,128,k,sink,l,el,ex,ei,ep,p,{}, {}};
 cold.main_div=flashinfer::uint_fastdiv(uint32_t(p));cold.extra_div=flashinfer::uint_fastdiv(uint32_t(ep));
 auto launch=[&](auto kernel,int rep){
 constexpr int sm=SmemLayoutMG<ModelType::DSV4,QkComputeMode::BF16>::TOTAL;
 auto ret=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sm);if(ret!=cudaSuccess)return int(ret);
 kernel<<<n*rep,BLOCK_THREADS,sm,stream>>>(q,kv,idx,ex,ei,out,lse,sink,cold);return int(cudaGetLastError());};
 if(variant>=4){
 int sm=SmemLayoutMG<ModelType::DSV4,QkComputeMode::BF16>::TOTAL;
 int ret=cudaFuncSetAttribute(hybrid,cudaFuncAttributeMaxDynamicSharedMemorySize,sm);if(ret)return ret;
 hybrid<<<160+variant,BLOCK_THREADS,sm,stream>>>(q,kv,idx,ex,ei,out,lse,sink,cold,160-variant);return int(cudaGetLastError());}
 if(variant==1)return launch(sparse_mla_prefill_mg_dual_kernel<ModelType::DSV4,QkComputeMode::BF16,64,0,0,1>,4);
 return launch(sparse_mla_prefill_mg_dual_kernel<ModelType::DSV4,QkComputeMode::BF16,64,0,0,2>,2);
}

#include <cuda_runtime.h>
// Keep the logical column IDs and the original top-k operator. Only R1 consumer layers.
__global__ void clear_live(float* dst, const int* lens, int W){
 int r=blockIdx.y, n=lens[r];
 for(int x=blockIdx.x*256+threadIdx.x;x<n;x+=gridDim.x*256) dst[r*W+x]=-__int_as_float(0x7f800000);
}
__global__ void selected(const unsigned* __restrict__ q,const unsigned char* __restrict__ cache,
 const float* __restrict__ weight, const int* __restrict__ lens, const int* __restrict__ table,
 const int* __restrict__ ids, float* dst, int W, int stride, int pitch, int count){
 int r=blockIdx.y, group=(threadIdx.x>>2)&7,t=threadIdx.x&3;
 int idx=(blockIdx.x*blockDim.x+threadIdx.x)/32*2;
 if(idx>=count)return;
 int n=lens[r];
 int b[2]={ids[r*count+idx],ids[r*count+idx+1]};
 unsigned a[2][8]; float scale[2];int col[2];
 if((unsigned)b[0]>=(unsigned)((n+7)/8) && (unsigned)b[1]>=(unsigned)((n+7)/8))return;
 #pragma unroll
 for(int j=0;j<2;j++){
   int valid=(unsigned)b[j]<(unsigned)((n+7)/8);
   int x=valid?b[j]*8+group:0;
   col[j]=valid?x:n;
   int page=table[r*stride+(x>>6)];
   const unsigned char* ptr=cache+(long long)pitch*page;
   scale[j]=reinterpret_cast<const float*>(ptr+8192)[x&63];
   #pragma unroll
   for(int k=0;k<8;k++) a[j][k]=reinterpret_cast<const unsigned*>(ptr)[(x&63)*32+4*k+t];
 }
 float acc[2]={0,0};
 #pragma unroll
 for(int h=0;h<4;h++){
   float d[4]={0,0,0,0};
   const unsigned* z=q+(r*32+h*8+group)*32+t;
   #pragma unroll
   for(int k=0;k<4;k++){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
       : "r"(a[0][2*k]),"r"(a[1][2*k]),"r"(a[0][2*k+1]),"r"(a[1][2*k+1]),"r"(z[k*8]),"r"(z[k*8+4]));
   }
   int i=r*32+h*8+t*2;
   #pragma unroll
   for(int j=0;j<2;j++) acc[j]+=fmaxf(d[2*j],0.f)*weight[i]+fmaxf(d[2*j+1],0.f)*weight[i+1];
 }
 #pragma unroll
 for(int j=0;j<2;j++){
   float v=acc[j]*scale[j];
   v+=__shfl_xor_sync(0xffffffff,v,1);
   v+=__shfl_xor_sync(0xffffffff,v,2);
   if(!t && col[j]<n) dst[r*W+col[j]]=v;
 }
}
extern "C" int launch(const unsigned* q,const unsigned char* kv,const float* w, const int* lens,
 const int* table,const int* ids,float* out, int rows,int W,int stride,int pitch,int count,cudaStream_t stream){
 clear_live<<<dim3(64,rows),256,0,stream>>>(out,lens,W);
 selected<<<dim3((count+7)/8,rows),128,0,stream>>>(q,kv,w,lens,table,ids,out,W,stride,pitch,count);
 return (int)cudaGetLastError();
}


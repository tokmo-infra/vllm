// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
// One 16-byte transaction per thread, one CTA per local token. The four
// tensors are already quantized/routed. No FP conversion, no receive copy.
__global__ void pack_rows(const uint4 *x, const uint4 *sf, const uint4 *ids,
                          const uint4 *prob, uint4 *packet) {
  int t=blockIdx.x, i=threadIdx.x;
  if (i>=148) return;
  uint4 v;
  if (i<128) v=x[t*128+i];
  else if (i<144) v=sf[t*16+(i-128)];
  else if (i<146) v=ids[t*2+(i-144)];
  else v=prob[t*2+(i-146)];
  packet[t*148+i]=v;
}
extern "C" int pack_ep8(const uint4 *x, const uint4 *sf, const uint4 *ids,
                        const uint4 *prob, uint4 *packet, int n, cudaStream_t stream) {
  if (n!=80 && n!=96) return int(cudaErrorInvalidValue);
  pack_rows<<<n,160,0,stream>>>(x,sf,ids,prob,packet);
  return int(cudaGetLastError());
}

// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>

namespace wide_ep8 {
// Preserve int32 bit patterns (including -1 and 288); never wrap an
// out-of-range int64 into a live expert. Two 16-byte ID outputs per row.
__device__ __forceinline__ unsigned narrow(int64_t id) {
  return id < INT32_MIN || id > INT32_MAX ? ~0u : unsigned(id);
}

template<bool Long>
__global__ void pack(const uint4 *x, const uint4 *sf, const void *ids,
                     const uint4 *prob, uint4 *packet) {
  int t=blockIdx.x, i=threadIdx.x;
  if (i>=148) return;
  uint4 v;
  if (i<128) v=x[t*128+i];
  else if (i<144) v=sf[t*16+i-128];
  else if (i<146) {
    int j=t*2+i-144;
    if constexpr (Long) {
      const auto *p=static_cast<const int64_t*>(ids)+4*j;
      v=make_uint4(narrow(p[0]),narrow(p[1]),narrow(p[2]),narrow(p[3]));
    } else v=static_cast<const uint4*>(ids)[j];
  } else v=prob[t*2+i-146];
  packet[t*148+i]=v;
}

extern "C" int wide_pack(const uint4 *x, const uint4 *sf, const void *ids,
                         const uint4 *prob, uint4 *packet, int n, int width,
                         cudaStream_t stream) {
  if ((n!=100 && n!=104 && n!=108 && n!=112) || (width!=4 && width!=8) ||
      !x || !sf || !ids || !prob || !packet ||
      ((uintptr_t(x)|uintptr_t(sf)|uintptr_t(ids)|uintptr_t(prob)|uintptr_t(packet)) & 15))
    return int(cudaErrorInvalidValue);
  if (width==8) pack<true><<<n,160,0,stream>>>(x,sf,ids,prob,packet);
  else pack<false><<<n,160,0,stream>>>(x,sf,ids,prob,packet);
  return int(cudaGetLastError());
}
} // namespace wide_ep8

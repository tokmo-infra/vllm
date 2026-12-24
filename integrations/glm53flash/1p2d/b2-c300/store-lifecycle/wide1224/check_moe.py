# SPDX-License-Identifier: Apache-2.0
"""Host only: execute the generated adapter with metadata tensors and stub launches."""

import ctypes as ct
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
MOE = HERE.parents[5] / "vllm/model_executor/layers/fused_moe"


class Tensor:
    device, is_cuda = "cuda:0", True

    def __init__(self, *shape, dtype="u8", ptr=4096, stride=None):
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype
        self.ptr, self.steps, self.size = ptr, stride, math.prod(shape)

    def data_ptr(self):
        return self.ptr

    def stride(self):
        return self.steps

    def numel(self):
        return self.size

    def element_size(self):
        return 1 if self.dtype in ("u8", "f8") else 4

    def is_contiguous(self):
        return self.steps is None

    def to(self, dtype):
        return self


def adapter():
    t = NS(
        uint8="u8",
        int32="i32",
        float32="f32",
        bfloat16="bf",
        float8_e4m3fn="f8",
        cuda=NS(current_stream=lambda dev: NS(cuda_stream=0)),
    )
    ml = ModuleType("vllm.model_executor.layers.fused_moe.glm53_moelab")
    with patch.dict(sys.modules, {"torch": t, ml.__name__: ml}):
        exec((MOE / "glm53_moelab.py").read_text(), vars(ml))
        for raw, allowed in [
            ("off", ()),
            ("104,112", (104, 112)),
            ("100,104,108,112", ml.WIDE),
        ]:
            os.environ["GLM_MOE_WIDE_ROWS"] = raw
            ml.wide_rows.cache_clear()
            for n in range(194):
                assert ml.full([n] * 8) == (n in (80, 96))
                assert ml.wide_full("packet_plan", [n] * 8) == (n in allowed)
                assert not ml.wide_full("packet", [n] * 8)
                assert not ml.wide_full("packet_plan", [n] * 6 + [n + 1, n - 1])
        trace = []

        def fn(name):
            return lambda *args: trace.append((name, args[-2])) or 0

        ml.functions = lambda mode: (None, fn("old"), None)
        ml.wide_functions = lambda: (None, fn("wide"), fn("rep"))
        env = {"torch": t, "_ct": ct}
        exec(
            "def _local_apply"
            + (MOE / "experts/flashinfer_cutlass_moe.py")
            .read_text()
            .split("def _local_apply")[1]
            .split("class FlashInferExperts")[0],
            env,
        )
        ws = [
            Tensor(n)
            for n in (
                896 * 256,
                7168 * 4,
                149 * 16,
                7168 * 1024,
                7168 * 128,
                7168 * 8192,
            )
        ]
        cal = Tensor(36, dtype="f32")
        ex = NS(
            _local64=(fn("base"), ws),
            ep_rank=0,
            g1_alphas=cal,
            g2_alphas=cal,
            _local_a2=cal,
            quant_config=NS(_moelab="packet_plan"),
            w1_scale=Tensor(36, 4096, 256, dtype="f8"),
            w2_scale=Tensor(36, 4096, 128, dtype="f8"),
        )
        for m in (640, 768, 800, 832, 864, 896):
            x = Tensor(m, 2048, stride=(2368, 1))
            sf = Tensor(m, 64, 4, ptr=6144, stride=(2368, 4, 1))
            ids = Tensor(m, 8, dtype="i32", ptr=6400, stride=(592, 1))
            p = Tensor(m, 8, dtype="f32", ptr=6432, stride=(592, 1))

            def apply(sf, x=x, ids=ids, p=p, m=m):
                return env["_local_apply"](
                    ex,
                    x,
                    sf,
                    ids,
                    p,
                    Tensor(36, 4096, 2048),
                    Tensor(36, 4096, 1024),
                    Tensor(m, 4096, dtype="bf"),
                )

            assert apply(sf) and trace[-1] == ("wide" if m > 768 else "old", 47)
            if m > 768:
                ex._replica = (
                    None,
                    Tensor(4608),
                    Tensor(14155792),
                    Tensor(7168),
                    Tensor(151 * 16),
                    384,
                )
                assert apply(sf) and trace[-1] == ("rep", 47)
                ex._replica[3].size = m * 8 - 1
                try:
                    apply(sf)
                except RuntimeError as err:
                    assert "workspace" in str(err)
                else:
                    raise AssertionError("short chosen accepted")
                del ex._replica
            if m in (800, 832, 864):
                for delta in (-1, 1):
                    sf.size = m * 256 + delta
                    assert not apply(sf)
            x.steps = ids.steps = p.steps = None
            sf = Tensor(m, 256)
            if m % 128:
                assert not apply(sf)
            sf.size = ((m + 127) // 128) * 128 * 256
            assert apply(sf) and trace[-1] == ("base", 15)
            print("adapter PASS", m, "direct", m * 256, "swizzled", sf.size)


def host():
    stub = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
using std::min;
#define __global__
#define __shared__
#define __device__
#define __forceinline__ inline
#define MOE3_UP_WARPS 8
#define MOE3_DOWN_WARPS 8
struct dim3 {int x,y; dim3(int x=0,int y=0):x(x),y(y){}} blockIdx,threadIdx,gridDim;
struct uint4 {uint32_t x,y,z,w;};
struct int4 {int x,y,z,w;};
struct uint2 {uint32_t x,y;};
struct float2 {float x,y;};
using __nv_bfloat16=uint16_t;
using __nv_bfloat162=uint32_t;
using cudaStream_t=void*;
constexpr int cudaErrorInvalidValue=1;
int cudaGetLastError(){return 0;}
void __syncthreads(){}
int atomicAdd(int*p,int x){int prev=*p;*p+=x;return prev;}
int4 make_int4(int a,int b,int c,int d){return {a,b,c,d};}
uint2 make_uint2(unsigned a,unsigned b){return {a,b};}
float2 __bfloat1622float2(uint32_t){return {};}
uint32_t __floats2bfloat162_rn(float,float){return 0;}
namespace flashinfer::megamoe::sm120_nvfp4 {
constexpr int kNbPerWarp=1,kRowsPerItem=128,kTile=8;
template<int N,typename... Ts> void item_gemm(Ts...){}
float native_nvfp4_glu(float,float,float,float){return 0;}
int quant16(float*,float,uint32_t*){return 0;}
}
int hits[151];
"""
    stub += """
uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){return {a,b,c,d};}
"""
    code = "".join(
        (HERE / "wide-moe" / name).read_text()
        for name in ("pack.cu", "packet_local_sm120.cu", "packet_replica_sm120.cu")
    )
    code = re.sub("^#include .*$", "", code, flags=re.M)
    code = re.sub("<<<.*?>>>", "", code)
    main = r"""
int main(){
  for(int n:{100,104,108,112}){
    std::vector<uint4> x(n*128), sf(n*16), ids(n*2), prob(n*2), out(n*148+1);
    std::vector<int64_t> large(n*8);
    for(int j=0;j<n*128;j++) x[j]={unsigned(j),1,2,3};
    for(int j=0;j<n*16;j++) sf[j]={unsigned(j),4,5,6};
    for(int j=0;j<n*2;j++){
      ids[j]={unsigned(j),287,288,~0u}; prob[j]={unsigned(j),7,8,9};
      large[j*4]=j; large[j*4+1]=287; large[j*4+2]=288; large[j*4+3]=1LL<<32;
    }
    for(bool lng:{false,true}){
      for(int t=0;t<n;t++){
        blockIdx.x=t;
        for(threadIdx.x=0;threadIdx.x<160;threadIdx.x++){
          if(lng) wide_ep8::pack<true>(
              x.data(),sf.data(),large.data(),prob.data(),out.data());
          else wide_ep8::pack<false>(
              x.data(),sf.data(),ids.data(),prob.data(),out.data());
        }
        auto r=out.data()+t*148;
        assert(!memcmp(r,x.data()+t*128,2048) && !memcmp(r+128,sf.data()+t*16,256));
        assert(!memcmp(r+144,ids.data()+t*2,32) && !memcmp(r+146,prob.data()+t*2,32));
      }
      assert(out.back().x==0);
    }
  }
  wide_packet_glm_local::Args a{};
  wide_packet_glm_replica::Args b{};
  for(int t=0;t<=1024;t++) if(t!=800 && t!=832 && t!=864 && t!=896){
    assert(wide_packet_glm_local::wide_local(&a,t,0,47,nullptr)==cudaErrorInvalidValue);
    assert(wide_packet_glm_replica::wide_replica(&b,t,0,0,47,nullptr)==cudaErrorInvalidValue);
  }
}
"""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(
            ["clang++", "-std=c++17", "-x", "c++", "-", "-o", d + "/host"],
            input=stub + code + main,
            text=True,
            check=True,
            env=dict(os.environ, TMPDIR=d),
        )
        subprocess.run([d + "/host"], check=True)
    print("host pack int32/int64 + planner rejection PASS")


if __name__ == "__main__":
    adapter()
    host()

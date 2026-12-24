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

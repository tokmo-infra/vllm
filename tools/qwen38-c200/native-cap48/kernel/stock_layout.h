#pragma once

// FlashInfer CUTLASS NVFP4, 83D: FC1 is [up, gate], FC2 is row major.
// Both SFA tables are [N/128][K/64][n%32][(n%128)/32][4].
#ifdef __CUDACC__
  #define SHARED_HD __host__ __device__ __forceinline__
#else
  #define SHARED_HD inline
#endif
namespace stock_layout {
SHARED_HD constexpr int row(int nb, int g, bool upper, int k, int inter) {
  if (k == inter) return nb * 16 + g + (upper ? 8 : 0);
  return nb * 8 + g + (upper ? 0 : inter);
}

SHARED_HD constexpr int weight_word(int row, int kc, int c, bool second_k,
                                    int k) {
  return row * (k / 8) + kc * 8 + c + (second_k ? 4 : 0);
}

SHARED_HD constexpr int scale_word(int row, int kc, int k) {
  return ((row / 128 * (k / 64) + kc) * 32 + row % 32) * 4 + (row % 128) / 32;
}
}  // namespace stock_layout
#undef SHARED_HD

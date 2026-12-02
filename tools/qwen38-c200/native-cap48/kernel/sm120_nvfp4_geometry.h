#pragma once

#include <cstddef>

#if defined(__CUDACC__)
  #define SM120_HD __host__ __device__
#else
  #define SM120_HD
#endif

namespace sm120_geometry {
constexpr int kNvAbi = 3;
constexpr int kMaxWorld = 16;
constexpr int kStockMaxLocalExperts = 256;
constexpr int kStockExperts = 512;
constexpr int kStockCapacity = 48;
constexpr bool stock_geometry(int world, int local, int cap, int h, int i,
                              int topk) {
  return world >= 2 && world <= kMaxWorld && kStockExperts % world == 0 &&
         local <= kStockMaxLocalExperts && local == kStockExperts / world &&
         cap == kStockCapacity && h == 2560 && i == 640 && topk == 10;
}
constexpr int kLegacyTopK = 8;
constexpr int kNvTopK = 16;
constexpr int kNvK64Words = 8;
constexpr int kK64PerStep = 4;

SM120_HD constexpr bool valid_topk(bool nv, int k) {
  return k >= 1 && k <= (nv ? kNvTopK : kLegacyTopK);
}

// Keep the legacy three-bit slot encoding for K<=8. The metadata word is
// still int32, and each row retains the same 16-byte metadata trailer.
SM120_HD constexpr int wire_stride(int topk) {
  return topk <= kLegacyTopK ? 8 : 16;
}
SM120_HD constexpr int encode_route(int token, int slot, int topk) {
  return token * wire_stride(topk) + slot;
}
SM120_HD constexpr int route_token(int meta, int topk) {
  return meta / wire_stride(topk);
}
SM120_HD constexpr int route_slot(int meta, int topk) {
  return meta % wire_stride(topk);
}
SM120_HD constexpr int flat_slot(int token, int slot, int topk) {
  return token * topk + slot;
}

SM120_HD constexpr std::size_t p2p_row(int expert, int world, int source,
                                       int cap, int slot) {
  return (std::size_t(expert) * world + source) * cap + slot;
}

SM120_HD constexpr std::size_t gin_row(int peer, int cap, int topk,
                                       int packed) {
  return std::size_t(peer) * cap * topk + packed;
}

SM120_HD constexpr bool valid_intermediate(bool nv, int inter) {
  return inter > 0 && inter % (nv ? 128 : 256) == 0;
}
SM120_HD constexpr int full_k64(int k) { return k / 256 * kK64PerStep; }
// Lane-major inside each K256 step, or inside the compact K128 tail. Each
// K64 is eight packed E2M1 u32 words in logical order (8 values per word).
SM120_HD constexpr int nv_act_word(int k, int word) {
  const int base = word / 32 * 32;
  const int local = word - base;
  const int lane_words = k / 8 - base >= 32 ? 8 : 4;
  return base + (local % 4) * lane_words + (local / 8) * 2 + (local / 4) % 2;
}
}  // namespace sm120_geometry

#undef SM120_HD

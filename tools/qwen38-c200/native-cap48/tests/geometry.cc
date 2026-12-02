#include "sm120_nvfp4_geometry.h"

constexpr bool accepts(int world, int local, int cap = 48) {
  return sm120_geometry::stock_geometry(world, local, cap, 2560, 640, 10);
}
static_assert(accepts(2, 256) && accepts(4, 128) && accepts(8, 64) &&
              accepts(16, 32));
static_assert(!accepts(0, 0) && !accepts(1, 512) && !accepts(3, 170));
static_assert(!accepts(7, 73) && !accepts(8, 63) && !accepts(8, 64, 49));
static_assert(!accepts(32, 16));
static_assert(!sm120_geometry::stock_geometry(8, 64, 48, 2560, 768, 10));
static_assert(!sm120_geometry::stock_geometry(8, 64, 48, 2560, 640, 8));
static_assert(sm120_geometry::p2p_row(255, 2, 1, 48, 47) == 24575);
static_assert(sm120_geometry::p2p_row(31, 16, 15, 48, 47) == 24575);

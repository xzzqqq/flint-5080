#pragma once

#include <cuda_runtime.h>

namespace flint::exl3 {
__device__ inline unsigned PackedWord(const short* src, int i) {
  if ((reinterpret_cast<size_t>(src) & 3) == 0) return reinterpret_cast<const unsigned*>(src)[i];
  auto h = reinterpret_cast<const unsigned short*>(src) + 2 * i;
  return h[0] | (unsigned(h[1]) << 16);
}

template <int K2>
__device__ void DecodeFragment(unsigned word, unsigned (&a)[4]) {
  int lane = threadIdx.x % 32;
  int bit = lane * (4 * K2), idx = bit / 32;
  unsigned prev = __shfl_sync(0xffffffff, word, idx ? idx - 1 : 4 * K2 - 1);
  unsigned cur = __shfl_sync(0xffffffff, word, idx);
  unsigned next = __shfl_sync(0xffffffff, word, idx + 1);
  unsigned history = __funnelshift_l(cur, prev, bit & 31);
  unsigned upcoming = __funnelshift_l(next, cur, bit & 31);

#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    unsigned bits[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int advance = (2 * pair + e + 1) * K2 / 2;
      unsigned code = __funnelshift_l(upcoming, history, advance) & 0xffff;
      // 1024..2044 are exact FP16 integers with consecutive bit patterns.
      bits[e] = __dp4a(code * 0x83DCD12Du, 0x01010101u, 0x6400u);
    }
    unsigned sums = __byte_perm(bits[0], bits[1], 0x5410);
    asm("fma.rn.f16x2 %0,%1,%2,%3;"
        : "=r"(a[pair])
        : "r"(sums), "r"(0x1eee1eeeu), "r"(0xc931c931u));
  }
}
}  // namespace flint::exl3

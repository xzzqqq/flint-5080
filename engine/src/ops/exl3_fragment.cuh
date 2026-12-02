#pragma once

#include <cuda_runtime.h>

namespace flint::exl3 {
constexpr int kMoeSegments = 12;
constexpr int kMoeGroupsPerSegment = 3;
constexpr int kMoePackChannels = 16 * kMoeSegments * kMoeGroupsPerSegment;

// Packed shape in 32-bit words: [segment, N tile, group, 4*K2 lanes, pack].
template <int K2>
__device__ size_t SegmentedWordOffset(int segment, int tile, int ntiles, int group, int lane,
                                      int pack) {
  const int index = ((segment * ntiles + tile) * kMoeGroupsPerSegment + group) * (4 * K2);
  return (size_t(index) + lane) * pack;
}

template <int K2, int Pack>
__device__ void LoadSegmentedTrellis(const short* trellis, int segment, int tile, int ntiles,
                                     int group, unsigned (&words)[Pack]) {
  static_assert(Pack == 2 || Pack == 4);
  const int lane = threadIdx.x % 32;
  if (segment >= kMoeSegments || lane >= 4 * K2) return;
  const auto* src = reinterpret_cast<const unsigned*>(trellis) +
                    SegmentedWordOffset<K2>(segment, tile, ntiles, group, lane, Pack);
  if constexpr (Pack == 4) {
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
                 : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
                 : "l"(src));
  } else {
    asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(words[0]), "=r"(words[1]) : "l"(src));
  }
}

template <bool Streaming = false>
__device__ inline unsigned PackedWord(const short* src, int i) {
  if ((reinterpret_cast<size_t>(src) & 3) == 0) {
    auto* address = reinterpret_cast<const unsigned*>(src) + i;
    if constexpr (Streaming) {
      unsigned word;
      asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(word) : "l"(address));
      return word;
    }
    return *address;
  }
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

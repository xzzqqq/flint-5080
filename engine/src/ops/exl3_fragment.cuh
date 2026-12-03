#pragma once

#include <cuda_fp16.h>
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
// Each word has four adjacent K tiles. The last 16 lanes of the second
// register bank are unused, so all 48 vector loads are coalesced.
template <int Groups>
__device__ void LoadDenseSegmentedTrellis(const short* trellis, int segment, int tile, int ntiles,
                                          int group, uint4& low, uint4& high) {
  int lane = threadIdx.x % 32;
  auto src = reinterpret_cast<const uint4*>(trellis) +
             (((segment * ntiles + tile) * Groups + group) * 48 + lane);
  auto load = [](const uint4* ptr, uint4& v) {
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
  };
  load(src, low);
  if (lane < 16) load(src + 32, high);
}

__device__ inline void DecodeFragment12Window(unsigned history, unsigned upcoming,
                                              unsigned (&a)[4]) {
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    unsigned bits[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int advance = (2 * pair + e + 1) * 6;
      unsigned code = advance < 16 ? (history >> (16 - advance)) & 0xffff
                                   : __funnelshift_lc(upcoming, history, advance - 16) & 0xffff;
      bits[e] = __dp4a(code * 0x83DCD12Du, 0x01010101u, 0x6400u);
    }
    unsigned sums = __byte_perm(bits[0], bits[1], 0x5410);
    asm("fma.rn.f16x2 %0,%1,%2,%3;"
        : "=r"(a[pair])
        : "r"(sums), "r"(0x1eee1eeeu), "r"(0xc931c931u));
  }
}

__device__ inline void DecodeFragment12(unsigned low, unsigned high, unsigned (&a)[4]) {
  int lane = threadIdx.x % 32, base = (lane / 2) * 3;
  auto word = [&](int index) {
    unsigned lo = __shfl_sync(0xffffffff, low, index & 31);
    unsigned hi = __shfl_sync(0xffffffff, high, index & 31);
    return index < 32 ? lo : hi;
  };
  bool odd = lane & 1;
  unsigned prev = word(odd ? base + 1 : (base ? base - 1 : 47));
  unsigned curr = word(base + (odd ? 2 : 0));
  unsigned peer = __shfl_xor_sync(0xffffffff, prev, 1);
  unsigned history = odd ? prev : __funnelshift_l(curr, prev, 16);
  unsigned upcoming = odd ? curr : __funnelshift_l(peer, curr, 16);
  DecodeFragment12Window(history, upcoming, a);
}

// Lane order of the two FP16 B fragments (high part and scaled residual).
__device__ inline size_t FragmentOffset(size_t row, int k, int col, int low) {
  int j = col % 32;
  int inner = j / 2 % 4 * 8 + j / 16 * 4 + j / 8 % 2 * 2 + j % 2;
  return row * (2 * k) + (low * k + col / 32 * 32 + inner);
}
__device__ inline void ApplyMma(const unsigned (&a)[4], const unsigned (&input)[2],
                                float (&acc)[4]) {
  // A is W-transpose (16 output columns); B is up to eight token rows.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(input[0]), "r"(input[1]));
}

constexpr int kPrefillHalfDrain = 4;

__device__ inline __half2 PackPrefillHalf(float x, float y) {
  // Trellis weights have magnitude below 4. At most 64 products of magnitude
  // 4 * 128 fit comfortably in the FP16 accumulator, even with rounding.
  return __floats2half2_rn(fminf(fmaxf(x, -128.f), 128.f), fminf(fmaxf(y, -128.f), 128.f));
}

__device__ inline void ApplyMmaHalf(const unsigned (&a)[4], const unsigned (&b)[2],
                                    unsigned (&acc)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      : "+r"(acc[0]), "+r"(acc[1])
      : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ inline void DrainMmaHalf(unsigned (&chunk)[2], float (&acc)[4]) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    __half2_raw pair{static_cast<unsigned short>(chunk[j]),
                     static_cast<unsigned short>(chunk[j] >> 16)};
    float2 values = __half22float2(pair);
    acc[2 * j] += values.x;
    acc[2 * j + 1] += values.y;
    chunk[j] = 0;
  }
}

}  // namespace flint::exl3

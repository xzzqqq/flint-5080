#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "exl3_moe_ops.h"

namespace {
using B = __nv_bfloat16;
// Permute each 32 input channels into adjacent pairs of MMA B fragments.
__device__ int BOffset(int c) {
  return (c / 32) * 32 + (c / 2 % 4) * 8 + (c / 16 % 2) * 4 + (c / 8 % 2) * 2 + c % 2;
}

constexpr int kPanel = 128;
constexpr int kWarps = 8;

// One warp owns a full 128-element Hadamard vector (four floats per lane).
__device__ void Hadamard(float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] *= 0.0883883461356163f;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      float other = __shfl_xor_sync(0xffffffff, v[i], d);
      v[i] = threadIdx.x & d ? other - v[i] : v[i] + other;
    }
  }
#pragma unroll
  for (int d = 1; d <= 2; d *= 2) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i & d) continue;
      float lo = v[i], hi = v[i + d];
      v[i] = lo + hi;
      v[i + d] = lo - hi;
    }
  }
}

__device__ int Frag(int row, int k, int col, int rows, int low) {
  int j = col % 32;
  int inner = j / 2 % 4 * 8 + j / 16 * 4 + j / 8 % 2 * 2 + j % 2;
  return ((row * 2 + low) * k + col / 32 * 32) + inner;
}
__device__ void Store(__half* dst, int row, int k, int col, int rows, float x) {
  __half hi = __float2half_rn(x);
  dst[Frag(row, k, col, rows, 0)] = hi;
  dst[Frag(row, k, col, rows, 1)] = __float2half_rn((x - __half2float(hi)) * 4096.f);
}
__device__ void MakeGroup(MoeGroupParams p) {
  __shared__ int counts[128], cursor[128], first_tile[128];
  int e = threadIdx.x, slots = p.tokens * 8;
  counts[e] = 0;
  __syncthreads();
  for (int s = e; s < slots; s += 128) atomicAdd(&counts[p.ids[s]], 1);
  __syncthreads();
  __shared__ int row_sums[4], tile_sums[4];
  int lane = e % 32, warp = e / 32;
  int rows = counts[e], tiles = (counts[e] + p.tile_rows - 1) / p.tile_rows;
  int tile_count = tiles;
#pragma unroll
  for (int off = 1; off < 32; off *= 2) {
    int r = __shfl_up_sync(0xffffffff, rows, off);
    int b = __shfl_up_sync(0xffffffff, tiles, off);
    if (lane >= off) {
      rows += r;
      tiles += b;
    }
  }
  if (lane == 31) {
    row_sums[warp] = rows;
    tile_sums[warp] = tiles;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 3; ++w)
    if (w < warp) {
      rows += row_sums[w];
      tiles += tile_sums[w];
    }
  cursor[e] = rows - counts[e];
  first_tile[e] = tiles - tile_count;
  if (e == 127) *p.num_tiles = tiles;
  __syncthreads();
  int begin = cursor[e], end = begin + counts[e], tile = first_tile[e];
  for (int row = begin; row < end; row += p.tile_rows, ++tile) {
    p.tile_expert[tile] = e;
    p.tile_begin[tile] = row;
    p.tile_end[tile] = min(row + p.tile_rows, end);
  }
  __syncthreads();
  for (int s = e; s < slots; s += 128) {
    int expert = p.ids[s], row = atomicAdd(&cursor[expert], 1);
    p.grouped_expert[row] = expert;
    p.grouped_token[row] = s;
    p.slot_to_grouped[s] = row;
  }
}

__global__ void PrepareMoeInput(MoeMmaParams p, const int* experts, __half* dst, int rows,
                                MoeGroupParams g) {
  if (blockIdx.x == 0) {
    MakeGroup(g);
    return;
  }
  int task = ((blockIdx.x - 1) * blockDim.x + threadIdx.x) / 32, row = task / 18, panel = task % 18,
      lane = threadIdx.x % 32;
  if (row >= rows) return;
  int slot = row, src = slot / 8, e = g.ids[slot];
  auto scale = static_cast<const __half*>(p.table[e].suh);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int c = panel * 128 + j * 32 + lane;
    x[j] = __bfloat162float(static_cast<const B*>(p.input)[src * p.k + c]) * __half2float(scale[c]);
  }
  Hadamard(x);
#pragma unroll
  for (int j = 0; j < 4; ++j) Store(dst, row, p.k, panel * 128 + j * 32 + lane, rows, x[j]);
}
template <int K2>
__device__ void Decode(unsigned word, unsigned (&a)[4]) {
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
__device__ void ApplyMma(const unsigned (&a)[4], const unsigned (&input)[2], float (&acc)[4]) {
  // A is W-transpose (16 output columns); B is up to eight token rows.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(input[0]), "r"(input[1]));
}

template <int K2, int K, bool Vector>
__device__ void Project(MoeMmaParams p, ExpertProjection expert, int begin, int rows, int panel,
                        int split_id, int group, int total) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int tile = panel * 4 + warp;
  int row = begin + min(lane / 4 % 4, rows - 1);
  if constexpr (K == 2304) row = p.source_rows[row];
  constexpr int stride = 2304 / 16;
  auto trellis = reinterpret_cast<const uint4*>(expert.trellis) + tile * K2;

  constexpr int tiles = K / 16 / 12, segments = 12 / 1, planes = 1 + 12 - segments;
  int start = split_id * segments * tiles;
  unsigned pre[tiles];
  auto fetch = [&](int t, bool valid) {
    unsigned x = 0;
    if (valid && lane < 4 * K2)
      asm volatile(
          "ld.global.cs.u32 %0,[%1];"
          : "=r"(x)
          : "l"(reinterpret_cast<const unsigned*>(trellis + (start + t) * stride * K2) + lane));
    return x;
  };
  auto quartet = [&](int seg, int q) {
    uint4 v = {};
    if (seg < 12 && lane < 4 * K2) {
      auto ptr = reinterpret_cast<const uint4*>(expert.trellis) +
                 (((seg * (2304 / 16) + tile) * 3 + q) * (4 * K2)) + lane;
      asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(ptr));
    }
    return v;
  };
  auto pairload = [&](int seg, int q) {
    uint2 v = {};
    if (seg < 12 && lane < 4 * K2) {
      auto addr = reinterpret_cast<const uint2*>(expert.trellis) +
                  (((seg * (2304 / 16) + tile) * 3 + q) * (4 * K2)) + lane;
      asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(v.x), "=r"(v.y) : "l"(addr));
    }
    return v;
  };
  if constexpr (Vector) {
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      if constexpr (K == 2304) {
        auto v = quartet(0, q);
        pre[4 * q] = v.x;
        pre[4 * q + 1] = v.y;
        pre[4 * q + 2] = v.z;
        pre[4 * q + 3] = v.w;
      } else {
        auto v = pairload(0, q);
        pre[2 * q] = v.x;
        pre[2 * q + 1] = v.y;
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < tiles; ++t) pre[t] = fetch(start + t, true);
  }
  float sum[4] = {};
#pragma unroll 1
  for (int seg = 0; seg < segments; ++seg) {
    int begin_tile = start + seg * tiles;
    uint4 input[tiles / 2];
#pragma unroll
    for (int j = 0; j < tiles / 2; ++j) {
      auto x = reinterpret_cast<const uint4*>(
                   static_cast<const __half*>(p.input) +
                   Frag(row, K, (begin_tile / 2 + j) * 32, total, lane / 16)) +
               lane % 4;
      asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];"
                   : "=r"(input[j].x), "=r"(input[j].y), "=r"(input[j].z), "=r"(input[j].w)
                   : "l"(x));
    }
    uint4 next4{};
    uint2 next2{};
    float chunk[4] = {}, acc[4] = {};
#pragma unroll
    for (int t = 0; t < tiles; ++t) {
      unsigned word = pre[t];
      if constexpr (Vector) {
        if constexpr (K == 2304) {
          if (t % 4 == 0) next4 = quartet(seg + 1, t / 4);
          if (t % 4 == 3) {
            pre[t - 3] = next4.x;
            pre[t - 2] = next4.y;
            pre[t - 1] = next4.z;
            pre[t] = next4.w;
          }
        } else {
          if (t % 2 == 0) next2 = pairload(seg + 1, t / 2);
          if (t % 2 == 1) {
            pre[t - 1] = next2.x;
            pre[t] = next2.y;
          }
        }
      } else
        pre[t] = fetch((seg + 1) * tiles + t, seg + 1 < segments);
      unsigned a[4];
      Decode<K2>(word, a);
      auto v = input[t / 2];
      unsigned b[2] = {t % 2 ? v.z : v.x, t % 2 ? v.w : v.y};
      ApplyMma(a, b, chunk);
      if (t % 8 == 7 || t == tiles - 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[j] += chunk[j];
          chunk[j] = 0;
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = lane % 4 * 2 + j % 2, col = tile * 16 + lane / 4 + j / 2 * 8;
      float lo = __shfl_xor_sync(0xffffffff, acc[j], 2);
      float v = fmaf(lo, 1.f / 4096.f, acc[j]);
      if (!split_id)
        sum[j] += v;
      else if (r < rows)
        p.parts[((begin + r) * planes + 1 + (split_id - 1) * segments + seg) * 2304 + col] = v;
    }
  }
  if (!split_id) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = lane % 4 * 2 + j % 2, col = tile * 16 + lane / 4 + j / 2 * 8;
      if (r < rows) p.parts[(begin + r) * planes * 2304 + col] = sum[j];
    }
  }
}

template <int K, bool Vector>
__global__ void GroupedMoeMma(MoeMmaParams p, int total) {
  int panels = p.n / 64, groups = *p.num_tiles, jobs = groups * panels * 1;
  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    int tile = job / (panels * 1), begin = p.tile_begin[tile], rows = p.tile_end[tile] - begin;
    int panel = job % panels, split_id = (job / panels) % 1;
    ExpertProjection expert = p.table[p.tile_expert[tile]];
    if (expert.k2 == (Vector ? -6 : 6))
      Project<6, K, Vector>(p, expert, begin, rows, panel, split_id, tile, total);
    else
      Project<7, K, Vector>(p, expert, begin, rows, panel, split_id, tile, total);
  }
}

// Round each expert output to BF16 before SwiGLU or routing weight multiplication.
__device__ void FinishPanel(MoeMmaParams p, int row, int panel, const __half* scale,
                            float (&v)[4]) {
  int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = 0;
    int col = panel * 128 + j * 32 + lane;
#pragma unroll
    for (int part = 0; part < 1; ++part) v[j] += p.parts[(row * 1 + part) * p.n + col];
  }
  Hadamard(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = __bfloat162float(
        __float2bfloat16_rn(v[j] * __half2float(scale[panel * 128 + j * 32 + lane])));
}
__global__ void ActivatePrepare(MoeMmaParams p, const ExpertProjection* down, const int* expert_ids,
                                __half* rotated, int rows) {
  int task = (blockIdx.x * blockDim.x + threadIdx.x) / 32, row = task / 9, panel = task % 9,
      lane = threadIdx.x % 32, k = p.n / 2;
  if (row >= rows) return;
  int e = expert_ids[row];
  auto scale = static_cast<const __half*>(p.table[e].svh);
  float g[4], u[4];
  FinishPanel(p, row, panel, scale, g);
  FinishPanel(p, row, panel + k / 128, scale, u);
  auto suh = static_cast<const __half*>(down[e].suh);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x = g[j];
    float act =
        (4.f * tanhf(x / 4.f)) * (1.f / (1.f + expf(-x))) * (25.f * tanhf(u[j] * (1.f / 25.f)));
    g[j] =
        __bfloat162float(__float2bfloat16_rn(act)) * __half2float(suh[panel * 128 + j * 32 + lane]);
  }
  Hadamard(g);
#pragma unroll
  for (int j = 0; j < 4; ++j) Store(rotated, row, k, panel * 128 + j * 32 + lane, rows, g[j]);
}
__global__ void FinishAccum(MoeMmaParams p, const int* ids, const int* map, const float* weights) {
  int token = blockIdx.y, panel = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32,
      slot = token * 8 + warp;
  int e = ids[slot], row = map[slot];
  float v[4];
  FinishPanel(p, row, panel, static_cast<const __half*>(p.table[e].svh), v);
  __shared__ float values[8][128];
  int order = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) order += ids[token * 8 + i] < e;
#pragma unroll
  for (int j = 0; j < 4; ++j) values[order][32 * j + lane] = __fmul_rn(weights[slot], v[j]);
  __syncthreads();
  if (threadIdx.x < 128) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = __fadd_rn(sum, values[i][threadIdx.x]);
    static_cast<B*>(p.output)[token * p.n + panel * 128 + threadIdx.x] = __float2bfloat16_rn(sum);
  }
}
}  // namespace
int flint_moe_mma_layout(MoeMmaParams p, const ExpertProjection* down, const int* grouped_expert,
                         const int* ids, const int* map, const float* weights, void* rotated,
                         int rows, void* stream, bool packed, MoeGroupParams group) {
  if (p.k != 2304 || p.n != 2304 || rows < 8 || rows > 64 || rows % 8) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  PrepareMoeInput<<<1 + (rows * 18 + 3) / 4, 128, 0, s>>>(
      p, grouped_expert, static_cast<__half*>(rotated), rows, group);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.input = rotated;
  if (packed)
    GroupedMoeMma<2304, true><<<672, 128, 0, s>>>(p, rows);
  else
    GroupedMoeMma<2304, false><<<672, 128, 0, s>>>(p, rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  ActivatePrepare<<<(rows * 9 + 3) / 4, 128, 0, s>>>(p, down, grouped_expert,
                                                     static_cast<__half*>(rotated), rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  p.k = p.n / 2;
  p.table = down;
  if (packed)
    GroupedMoeMma<1152, true><<<672, 128, 0, s>>>(p, rows);
  else
    GroupedMoeMma<1152, false><<<672, 128, 0, s>>>(p, rows);
  if (auto error = cudaGetLastError(); error != cudaSuccess) return error;
  FinishAccum<<<dim3(p.n / 128, rows / 8), 256, 0, s>>>(p, ids, map, weights);
  return cudaGetLastError();
}

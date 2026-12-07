#include <math_constants.h>

#include <type_traits>

#include "attention_ops.h"
#include "attn_prefill_mma.cuh"
#include "attn_scalar.cuh"
#include "dense_prepare.cuh"

using namespace flint::attn_detail;

namespace {
// One warp owns (query token, Q head) and four consecutive output channels per lane.
// The CTA stages eight keys of one KV head for all its query warps.
constexpr int kMaxSplits = 32;
constexpr int kKeyTile = 8, kQueryTile = 8;

struct alignas(8) Channels {
  B x[4];
};
enum class Mode { Target, Draft, Prewritten };

template <Mode mode, class Params>
__global__ void Flash(Params p, int first) {
  constexpr bool draft = mode == Mode::Draft;
  constexpr bool prewritten = mode == Mode::Prewritten;
  __shared__ __align__(16) B keys[kKeyTile][128], values[kKeyTile][128];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  constexpr int group = draft ? 4 : 3;
  int tile = blockIdx.y * kQueryTile, row = tile + warp / group;
  int kv_head = blockIdx.x, head = kv_head * group + warp % group, query = row * (8 * group) + head;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int split = blockIdx.z, splits = gridDim.z;
  int tile_end = base + min(tile + kQueryTile, p.tokens);
  // The draft ring reserves an extra block so new keys cannot overwrite live history.
  int window = draft ? p.capacity - p.tokens : p.capacity;
  bool sliding = p.sliding;
  int tile_begin = sliding ? max(0, base + tile + 1 - window) : (draft ? first : 0);
  // Assign absolute key tiles to splits. Every causal row then reduces its
  // prefix in the same order, including partial and wrapped verify blocks.
  int first_tile = tile_begin / kKeyTile;
  int start = (first_tile + (split - first_tile % splits + splits) % splits) * kKeyTile;
  int end = tile_end;
  int q_depth = (!draft && p.tree && row < p.tokens) ? int(p.tree->depth[row]) : row;
  int pos = base + q_depth;
  int begin = sliding ? max(0, pos + 1 - window) : tile_begin;

  bool active = row < p.tokens;
  float peak = !draft && split == 0 && active ? Get(p.sink, query) : -CUDART_INF_F;
  float denom = !draft && split == 0 ? 1.f : 0.f;
  float acc[4] = {}, q[4];
  if (active && start < end) {
    Channels pack = reinterpret_cast<const Channels*>(p.q)[query * 32 + lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = float(pack.x[i]);
  }

  // Cache-only clients historically round normalized probabilities to BF16.
  // Replay their logits after finding the denominator, without allocating scores.
  for (int pass = 0; pass < (prewritten ? 2 : 1); ++pass) {
    for (int key_tile = start; key_tile < end; key_tile += kKeyTile * splits) {
      int count = min(kKeyTile, end - key_tile);
      for (int i = threadIdx.x; i < count * 16; i += blockDim.x) {
        int j = i / 16, key = key_tile + j;
        bool fresh = mode == Mode::Target && key >= base;
        int slot = fresh ? key - base : key % p.capacity;
        size_t vec = (size_t(slot) * 8 + kv_head) * 16 + i % 16;
        reinterpret_cast<uint4*>(keys[j])[i % 16] =
            static_cast<const uint4*>(fresh ? p.k_new : p.cache_k)[vec];
        if (!prewritten || pass)
          reinterpret_cast<uint4*>(values[j])[i % 16] =
              static_cast<const uint4*>(fresh ? p.v_new : p.cache_v)[vec];
      }
      __syncthreads();
      if (active) {
        int lo = max(0, begin - key_tile);
        int hi = (draft || (!draft && p.tree)) ? count : min(count, pos - key_tile + 1);
        for (int j = lo; j < hi; ++j) {
          int key = key_tile + j;
          int tree_dist = pos - key;
          if constexpr (!draft) {
            if (p.tree) {
              if (key >= base) {
                int k_tok = key - base;
                if (!((p.tree->mask[row] >> k_tok) & 1)) continue;
                tree_dist = q_depth - int(p.tree->depth[k_tok]);
              } else if (tree_dist < 0) {
                continue;
              }
            }
          }
          Channels k = reinterpret_cast<const Channels*>(keys[j])[lane];
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) dot += q[i] * float(k.x[i]);
#pragma unroll
          for (int d = 16; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d);
          float score = 0;
          if (lane == 0) {
            constexpr float scale = 0.08838834764831845f;
            if constexpr (draft) {
              score = dot * scale;
            } else {
              int dist = tree_dist;
              float bias = dist < 1024 ? Get(p.rel, query * 1024 + dist) : 0.f;
              score = Round(Round(Round(dot) * scale) + bias);
            }
          }
          score = __shfl_sync(0xffffffff, score, 0);
          float old_scale = 1.f, weight;
          if (prewritten && pass) {
            weight = Round(expf(score - peak) / denom);
          } else {
            float next = fmaxf(peak, score);
            old_scale = expf(peak - next);
            weight = expf(score - next);
            denom = fmaf(denom, old_scale, weight);
            peak = next;
          }
          if (!prewritten || pass) {
            Channels v = reinterpret_cast<const Channels*>(values[j])[lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(weight, float(v.x[i]), acc[i] * old_scale);
          }
        }
      }
      __syncthreads();
    }
  }
  if (!active) return;
  if (splits == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      Put(p.y, query * 128 + lane * 4 + i, prewritten ? acc[i] : acc[i] / denom);
  } else {
    float* part =
        p.scores + (size_t(split) * p.tokens * (8 * group) + query) * FLINT_ATTENTION_PARTIAL;
    if (!lane) {
      part[0] = peak;
      part[1] = denom;
    }
    // Combine skips the numerator of empty splits.
    if (denom) {
#pragma unroll
      for (int i = 0; i < 4; ++i) part[2 + lane * 4 + i] = acc[i];
    }
  }
}

template <bool Prepare = false>
__global__ void Combine(const float* scores, void* y, int tokens, int splits,
                        DenseAttentionInput dst = {}) {
  __shared__ float scales[kMaxSplits], denominator;
  int c = threadIdx.x, query = blockIdx.y * gridDim.x + blockIdx.x;
  const float* part = scores + query * FLINT_ATTENTION_PARTIAL;
  size_t stride = size_t(tokens) * gridDim.x * FLINT_ATTENTION_PARTIAL;
  if (c < 32) {
    float peak = c < splits ? part[c * stride] : -CUDART_INF_F;
    float largest = peak;
#pragma unroll
    for (int d = 16; d; d /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, d));
    float scale = expf(peak - largest);
    scales[c] = scale;
    float sum = c < splits ? part[c * stride + 1] * scale : 0.f;
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!c) denominator = sum;
  }
  __syncthreads();
  float sum = 0.f;
  for (int s = 0; s < splits; ++s)
    if (scales[s]) sum = fmaf(scales[s], part[s * stride + 2 + c], sum);
  if constexpr (Prepare) {
    __shared__ B head[128];
    head[c] = __float2bfloat16_rn(sum / denominator);
    __syncthreads();
    if (c < 32) flint::dense::PrepareCombined(dst, head, query);
  } else {
    Put(y, query * 128 + c, sum / denominator);
  }
}

template <int Keys>
struct alignas(16) SwaTile {
  B k[Keys][136], v[Keys][136];  // Pad one vector per row for the warp matrix loads.
};

template <bool Draft = false, int Keys>
__device__ void StageSwaTile(SwaTile<Keys>& tile, AttentionParams p, int start, int base, int end) {
  if constexpr (Keys == 16) {
    int slot = start % p.capacity;
    if (slot + Keys <= p.capacity && start + Keys <= (Draft ? end : base)) {
      size_t first = (size_t(slot) * 8 + blockIdx.x) * 16;
      auto* keys = static_cast<const uint4*>(p.cache_k) + first;
      auto* values = static_cast<const uint4*>(p.cache_v) + first;
#pragma unroll
      for (int i = threadIdx.x; i < Keys * 16; i += 128) {
        int row = i / 16, col = i % 16;
        CopyAsync(&tile.k[row][8 * col], keys + row * 128 + col, 16);
        CopyAsync(&tile.v[row][8 * col], values + row * 128 + col, 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      return;
    }
  }
#pragma unroll
  for (int i = threadIdx.x; i < Keys * 16; i += 128) {
    int row = i / 16, col = i % 16;
    int key = min(start + row, end - 1);  // Keep the source address valid even on zero-fill.
    bool fresh = !Draft && key >= base;
    int slot = fresh ? key - base : key % p.capacity;
    size_t src = (size_t(slot) * 8 + blockIdx.x) * 16 + col;
    int bytes = start + row < end ? 16 : 0;
    CopyAsync(&tile.k[row][8 * col], static_cast<const uint4*>(fresh ? p.k_new : p.cache_k) + src,
              bytes);
    CopyAsync(&tile.v[row][8 * col], static_cast<const uint4*>(fresh ? p.v_new : p.cache_v) + src,
              bytes);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// Warps 0/2 and 1/3 process the same query rows and disjoint 64-channel PV halves.
template <bool draft, bool Tree = false>
__global__ void SwaDecodeMma(AttentionParams p) {
  constexpr int Keys = 16, Columns = 8;
  constexpr int heads = draft ? 4 : 3;
  __shared__ SwaTile<Keys> stages[2];
  int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int row = threadIdx.x / 32 % 2 * 16 + group;
  int split = blockIdx.z, kv = blockIdx.x;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int rows = p.tokens * heads, end = base + p.tokens;
  int window = draft ? p.capacity - p.tokens : p.capacity;
  int first = max(0, base + 1 - window);
  if (split * 16 >= end) {
    // All live short-prefix tiles precede this split. Combine needs only the
    // two reduction scalars; it never reads an empty numerator.
    if (threadIdx.x < rows) {
      int qr = threadIdx.x;
      int idx = (qr / heads * 8 + kv) * heads + qr % heads;
      float* out = p.scores + (split * 8 * rows + idx) * FLINT_ATTENTION_PARTIAL;
      out[0] = -CUDART_INF_F;
      out[1] = 0.f;
    }
    return;
  }
  uint32_t packed_depths = 0x00fac688u;
  if constexpr (!draft && Tree) {
    packed_depths = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) packed_depths |= (uint32_t(p.tree->depth[i]) & 7u) << (3 * i);
  }
  int query[2], pos[2];
  uint8_t qmask[2];
  float peak[2], denom[2];
  FragA q[8]{};
  int column_base = (threadIdx.x / 64) * Columns;
  FragC acc[Columns]{};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    int tok = qr / heads;
    pos[r] = base + ((!draft && Tree && qr < rows) ? int(p.tree->depth[tok]) : tok);
    qmask[r] = (!draft && Tree && qr < rows) ? p.tree->mask[tok] : 0xffu;
    query[r] = (qr / heads * 8 + kv) * heads + qr % heads;
    bool valid = qr < rows;
    bool sink = !draft && valid && split == 0;
    peak[r] = sink ? Get(p.sink, query[r]) : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
    if (valid) {
      const unsigned* input = static_cast<const unsigned*>(p.q) + query[r] * 64 + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        q[k].x[r] = input[k * 8];
        q[k].x[r + 2] = input[k * 8 + 4];
      }
    }
  }
  // Anchor the reduction to absolute key tiles even when successive verify blocks overlap.
  int first_tile = first / Keys, splits = gridDim.z;
  int tile = first_tile + (split - first_tile % splits + splits) % splits;
  const int stride = splits * Keys;
  int start = tile * Keys;
  if (start < end) StageSwaTile<draft>(stages[0], p, start, base, end);
  for (int stage = 0; start < end; start += stride, stage ^= 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // Publish the new tile and retire every reader of the buffer we reuse next.
    __syncthreads();
    if (start + stride < end) StageSwaTile<draft>(stages[stage ^ 1], p, start + stride, base, end);
    const auto& keys = stages[stage].k;
    const auto& values = stages[stage].v;
    FragC scores[2]{};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const auto* key = reinterpret_cast<const unsigned*>(keys[n * 8 + group]) + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) MmaBf16(scores[n], q[k], {{key[k * 8], key[k * 8 + 4]}});
    }
    const bool tree_tile = (!draft && Tree) && (start + Keys > base);
    float old[2];
    FragA prob;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float next = peak[r];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int key = start + n * 8 + pair * 2 + j;
          int dist = pos[r] - key;
          bool masked = row + 8 * r >= rows || key >= end;
          if constexpr (!draft && Tree) {
            if (tree_tile && key >= base && key < end) {
              int k_tok = key - base;
              masked = masked || !((qmask[r] >> k_tok) & 1);
              dist = (pos[r] - base) - int((packed_depths >> (3 * k_tok)) & 7u);
            } else {
              masked = masked || dist >= window || dist < 0;
            }
          } else {
            masked = masked || dist >= window || (!draft && dist < 0);
          }
          float& x = scores[n].x[2 * r + j];
          if (masked)
            x = -CUDART_INF_F;
          else if constexpr (draft)
            x *= 0.08838834764831845f;
          else
            x = Round(Round(Round(x) * 0.08838834764831845f) +
                      (dist < 1024 ? Get(p.rel, query[r] * 1024 + dist) : 0.f));
          next = fmaxf(next, x);
        }
      }
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
      next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
      float safe = next == -CUDART_INF_F ? 0.f : next;
      old[r] = expf(peak[r] - safe);
      peak[r] = next;
      float sum = 0;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        float a = expf(scores[n].x[2 * r] - safe), b = expf(scores[n].x[2 * r + 1] - safe);
        sum += a + b;
        prob.x[n * 2 + r] = unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
                            (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
      }
      sum += __shfl_xor_sync(~0u, sum, 1);
      sum += __shfl_xor_sync(~0u, sum, 2);
      denom[r] = fmaf(denom[r], old[r], sum);
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      FragB val;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        int key = pair * 2 + k * 8, col = (column_base + c) * 8 + group;
        val.x[k] = __bfloat16_as_ushort(values[key][col]) |
                   (unsigned(__bfloat16_as_ushort(values[key + 1][col])) << 16);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[c].x[j] *= old[j / 2];
      MmaBf16(acc[c], prob, val);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row + r * 8 >= rows) continue;
    float* out = p.scores + (split * 8 * rows + query[r]) * FLINT_ATTENTION_PARTIAL;
    if (!pair && !column_base) {
      out[0] = peak[r];
      out[1] = denom[r];
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c)
      if (denom[r]) {
        if (!(reinterpret_cast<uintptr_t>(p.scores) & 7)) {
          *reinterpret_cast<float2*>(out + 2 + (column_base + c) * 8 + pair * 2) =
              make_float2(acc[c].x[2 * r], acc[c].x[2 * r + 1]);
        } else {
          out[2 + (column_base + c) * 8 + pair * 2] = acc[c].x[2 * r];
          out[3 + (column_base + c) * 8 + pair * 2] = acc[c].x[2 * r + 1];
        }
      }
  }
}

__device__ unsigned Bf16Pair(float a, float b) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
         (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

__device__ unsigned SwaHalfPair(unsigned packed) {
  __nv_bfloat162_raw bits{uint16_t(packed), uint16_t(packed >> 16)};
  float2 x = __bfloat1622float2(__nv_bfloat162(bits));
  return HalfPair(x.x, x.y);
}

template <int Keys>
__device__ void LoadPrefillTile(PrefillKvTile<Keys>& tile, AttentionParams p, int start, int base,
                                int end) {
  auto copy = [&](int i, int slot, bool fresh, bool valid) {
    int r = i / 16, col = i % 16, dst = tile.Column(r, col);
    size_t ix = (size_t(slot) * 8 + blockIdx.x) * 16 + col;
    auto k = static_cast<const uint4*>(fresh ? p.k_new : p.cache_k);
    auto v = static_cast<const uint4*>(fresh ? p.v_new : p.cache_v);
    CopyAsync(&tile.keys[r][dst], k + ix, valid ? 16 : 0);
    CopyAsync(&tile.values[r][dst], v + ix, valid ? 16 : 0);
  };
  bool fresh = start >= base;
  int slot = fresh ? start - base : start % p.capacity;
  if (start + Keys <= end && (fresh || (start + Keys <= base && slot + Keys <= p.capacity))) {
#pragma unroll
    for (int i = threadIdx.x; i < Keys * 16; i += 128) copy(i, slot + i / 16, fresh, true);
    asm volatile("cp.async.commit_group;" ::: "memory");
    return;
  }

#pragma unroll
  for (int i = threadIdx.x; i < Keys * 16; i += 128) {
    int key = min(start + i / 16, end - 1);
    bool from_chunk = key >= base;
    copy(i, from_chunk ? key - base : key % p.capacity, from_chunk, start + i / 16 < end);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool Project, bool HalfAccum, bool HalfQK = false>
__global__ void SwaPrefillMma(AttentionParams p, const void* table = nullptr,
                              const void* rel_scale = nullptr) {
  constexpr bool Wide = Project && HalfAccum;
  constexpr int Keys = Wide ? 64 : 32;
  __shared__ PrefillKvTile<Keys> tiles[Wide ? 1 : 2];
  // The latest query tiles have the most causal work at the start of a prompt.
  int lane = threadIdx.x % 32, pair = lane % 4, first = (gridDim.y - 1 - blockIdx.y) * 64;
  int row = first + threadIdx.x / 32 * 16 + lane / 4;
  int base = Position(p.position, p.d_pos, p.pos_offset);
  int begin = max(0, base + first / 3 + 1 - p.capacity);
  int end = base + min(p.tokens, (first + 63) / 3 + 1);
  int query[2], pos[2];
  FragA q[8]{};
  float peak[2], denom[2] = {1.f, 1.f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + 8 * r;
    query[r] = qr < p.tokens * 3 ? QueryIndex(qr) : -1;
    pos[r] = base + qr / 3;
    if constexpr (HalfAccum)
      peak[r] = query[r] >= 0 ? Get(p.sink, query[r]) * kLog2e : 0.f;
    else
      peak[r] = query[r] >= 0 ? Get(p.sink, query[r]) : 0.f;
    if (query[r] >= 0) {
      auto* input = static_cast<const unsigned*>(p.q) + query[r] * 64 + pair;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        q[k].x[r] = input[k * 8];
        q[k].x[r + 2] = input[k * 8 + 4];
      }
    }
  }
  if constexpr (HalfQK) {
#pragma unroll
    for (auto& fragment : q)
#pragma unroll
      for (auto& x : fragment.x) {
        x = SwaHalfPair(x);
        asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(x) : "r"(0x30003000u));
      }
  }
  constexpr int tile_keys = Keys;
  B* bias_tile = nullptr;
  if constexpr (Project) bias_tile = WarpBias<tile_keys>();
  FragA rq{};
  if constexpr (Project) rq = RelativeQuery<false>(p.rel, rel_scale, row, p.tokens, base);
  const int last_pos = base + (first + threadIdx.x / 32 * 16 + 15) / 3;
  FragC acc[16]{};
  if constexpr (!Wide) LoadPrefillTile(tiles[0], p, begin, base, end);
  for (int start = begin, stage = 0; start < end; start += Keys, stage ^= 1) {
    // Wide tiles reuse one buffer. Each copy issuer converts its own vectors
    // after wait_group. The CTA barrier then publishes the converted tile.
    if constexpr (Wide) {
      __syncthreads();
      LoadPrefillTile(tiles[0], p, start, base, end);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    auto& tile = tiles[Wide ? 0 : stage];
    if constexpr (Wide) {
#pragma unroll
      for (int i = threadIdx.x; i < Keys * 16; i += 128) {
        auto convert = [](uint4 v) {
          return make_uint4(SwaHalfPair(v.x), SwaHalfPair(v.y), SwaHalfPair(v.z), SwaHalfPair(v.w));
        };
        auto& v = tile.values[i / 16][tile.Column(i / 16, i % 16)];
        v = convert(v);
        if constexpr (HalfQK) {
          auto& k = tile.keys[i / 16][tile.Column(i / 16, i % 16)];
          k = convert(k);
        }
      }
    }
    __syncthreads();
    if (!Wide && start + Keys < end) LoadPrefillTile(tiles[stage ^ 1], p, start + Keys, base, end);
    FragC scores[Keys / 8]{};
    if constexpr (Wide) {
      WideQK<HalfQK>(scores, q, tile);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
          FragB key;
          int key_row = n * 8 + lane % 8;
          auto* ptr = &tile.keys[key_row][tile.Column(key_row, k * 2 + lane / 8 % 2)];
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                       : "=r"(key.x[0]), "=r"(key.x[1])
                       : "r"(uint32_t(__cvta_generic_to_shared(ptr)))
                       : "memory");
          MmaBf16(scores[n], q[k], key);
        }
      }
    }
    if constexpr (Project) RelativeTile<tile_keys>(rq, table, last_pos - start, bias_tile);
    FragA prob[Keys / 16], residual[Keys / 16];
    float old[2];
    // Wide scores use base-two units; exact scores keep the BF16 rounding points
    // and natural-exponential softmax of the reference.
    auto exponential = [](float x) {
      if constexpr (HalfAccum)
        return PrefillExp2(x);
      else
        return expf(x);
    };
    auto softmax = [&]<bool Interior>() {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float next = peak[r];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int dist = pos[r] - (start + n * 8 + pair * 2 + j);
            auto& score = scores[n].x[r * 2 + j];
            if (!Interior && (query[r] < 0 || dist < 0 || dist >= p.capacity))
              score = -CUDART_INF_F;
            else if constexpr (HalfAccum)
              score = score * ((HalfQK ? 8.f : 1.f) * 0.08838834764831845f * kLog2e) +
                      ((Interior || dist < 1024)
                           ? (Project ? float(bias_tile[(lane / 4 + 8 * r) * (tile_keys + 8) +
                                                        last_pos - start - dist])
                                      : Get(p.rel, query[r] * 1024 + dist))
                           : 0.f) *
                          kLog2e;
            else {
              float bias = (Interior || dist < 1024) ? Get(p.rel, query[r] * 1024 + dist) : 0.f;
              score = Round(Round(Round(score) * 0.08838834764831845f) + bias);
            }
            next = fmaxf(next, score);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exponential(peak[r] - safe);
        peak[r] = next;
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) {
          float a = exponential(scores[n].x[r * 2] - safe),
                b = exponential(scores[n].x[r * 2 + 1] - safe);
          sum += a + b;
          int index = (n % 2) * 2 + r;
          if constexpr (HalfAccum) {
            prob[n / 2].x[index] = HalfPair(0.25f * a, 0.25f * b);
          } else {
            prob[n / 2].x[index] = Bf16Pair(a, b);
            residual[n / 2].x[index] = Bf16Pair(a - Round(a), b - Round(b));
          }
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        denom[r] = fmaf(denom[r], old[r], sum);
      }
    };
    if (first + 63 < p.tokens * 3 && start >= base + (first + 63) / 3 + 1 - min(1024, p.capacity) &&
        start + Keys - 1 <= base + first / 3)
      softmax.template operator()<true>();
    else
      softmax.template operator()<false>();
    if constexpr (Wide)
      WidePV(acc, prob, tile, old);
    else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        std::conditional_t<HalfAccum, unsigned[2], FragC> panel{};
#pragma unroll
        for (int k = 0; k < Keys / 16; ++k) {
          FragB value;
          int value_row = k * 16 + lane % 16;
          auto* ptr = &tile.values[value_row][tile.Column(value_row, c)];
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                       : "=r"(value.x[0]), "=r"(value.x[1])
                       : "r"(uint32_t(__cvta_generic_to_shared(ptr)))
                       : "memory");
          if constexpr (HalfAccum) {
            value = {{SwaHalfPair(value.x[0]), SwaHalfPair(value.x[1])}};
            MmaHalf(panel, prob[k], value);
          } else {
            MmaBf16(panel, residual[k], value);
            MmaBf16(panel, prob[k], value);
          }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 x;
          if constexpr (HalfAccum)
            x = UnpackHalf(panel[r]);
          else
            x = make_float2(panel.x[2 * r], panel.x[2 * r + 1]);
          acc[c].x[r * 2] = fmaf(acc[c].x[r * 2], old[r], x.x);
          acc[c].x[r * 2 + 1] = fmaf(acc[c].x[r * 2 + 1], old[r], x.y);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (query[r] < 0) continue;
    const float output_scale = 4.f / denom[r];
    auto* out = static_cast<unsigned*>(p.y) + query[r] * 64 + pair;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      if constexpr (HalfAccum)
        out[4 * c] = Bf16Pair(acc[c].x[2 * r] * output_scale, acc[c].x[2 * r + 1] * output_scale);
      else
        out[4 * c] = Bf16Pair(acc[c].x[2 * r] / denom[r], acc[c].x[2 * r + 1] / denom[r]);
    }
  }
}

bool UseSwaPrefillMma(int tokens, int sliding, int match_batched_reductions) {
  return sliding && tokens > 8 && !match_batched_reductions;
}

template <Mode mode, class Params>
int LaunchFlash(Params p, int first, int splits, void* stream) {
  if (splits < 1 || splits > kMaxSplits) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream);
  if constexpr (mode == Mode::Target) {
    if (UseSwaPrefillMma(p.tokens, p.sliding, p.match_batched_reductions)) {
      dim3 grid(8, (3 * p.tokens + 63) / 64);
      if (p.tokens > kMaxExactPrefillTokens)
        SwaPrefillMma<false, true><<<grid, 128, 0, s>>>(p);
      else
        SwaPrefillMma<false, false><<<grid, 128, 0, s>>>(p);
      return cudaGetLastError();
    }
  }
  int rows = p.tokens < kQueryTile ? p.tokens : kQueryTile;
  dim3 grid(8, (p.tokens + kQueryTile - 1) / kQueryTile, splits);
  constexpr int group = mode == Mode::Draft ? 4 : 3;
  if (mode != Mode::Prewritten && p.sliding && p.tokens >= 1 && p.tokens <= 8 && splits > 1 &&
      !first && !p.match_batched_reductions)
    if (mode == Mode::Target && p.tree)
      SwaDecodeMma<false, true><<<dim3(8, 1, splits), 128, 0, s>>>(p);
    else
      SwaDecodeMma<mode == Mode::Draft, false><<<dim3(8, 1, splits), 128, 0, s>>>(p);
  else
    Flash<mode><<<grid, rows * group * 32, 0, s>>>(p, first);
  auto status = cudaGetLastError();
  if (status || splits == 1) return status;
  Combine<false><<<dim3(8 * group, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits);
  return cudaGetLastError();
}
}  // namespace

int flint_attention_splits(int capacity) { return capacity > 8192 ? kMaxSplits : 16; }
int flint_target_attention_splits(int capacity, int tokens, int sliding,
                                  int match_batched_reductions) {
  return UseSwaPrefillMma(tokens, sliding, match_batched_reductions)
             ? 1
             : flint_attention_splits(capacity);
}
int flint_bidirectional_attention(AttentionParams p, int first, int splits, void* s) {
  return LaunchFlash<Mode::Draft>(p, first, splits, s);
}
int flint_swa_verify_partials(AttentionParams p, int splits, void* stream) {
  if (p.tokens != 8 || !p.sliding || !p.scores || !p.k_new || !p.v_new || splits <= 1 ||
      splits > kMaxSplits || p.match_batched_reductions)
    return cudaErrorInvalidValue;
  if (p.tree)
    SwaDecodeMma<false, true><<<dim3(8, 1, splits), 128, 0, static_cast<cudaStream_t>(stream)>>>(p);
  else
    SwaDecodeMma<false, false>
        <<<dim3(8, 1, splits), 128, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError();
}
int flint_swa_verify_combine(AttentionParams p, int splits, DenseAttentionInput dst, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  if (dst.fragments)
    Combine<true><<<dim3(24, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits, dst);
  else
    Combine<false><<<dim3(24, p.tokens), 128, 0, s>>>(p.scores, p.y, p.tokens, splits);
  return cudaGetLastError();
}
int flint_attention_forward(AttentionParams p, void* s) {
  if (p.tokens < 1 || p.position < 0 || p.capacity < 1 ||
      (!p.sliding && p.position > p.capacity - p.tokens) || bool(p.k_new) != bool(p.v_new))
    return cudaErrorInvalidValue;
  if (!p.k_new) return LaunchFlash<Mode::Prewritten>(p, 0, 1, s);
  int splits =
      flint_target_attention_splits(p.capacity, p.tokens, p.sliding, p.match_batched_reductions);
  if (splits > 1 && !p.scores) return cudaErrorInvalidValue;
  return LaunchFlash<Mode::Target>(p, 0, splits, s);
}

int flint_prefill_relative(AttentionParams p, const void* table, const void* rel_scale,
                           void* stream) {
  if (p.tokens <= kMaxExactPrefillTokens || !p.sliding || !p.rel || !table || !rel_scale ||
      !p.k_new || !p.v_new)
    return cudaErrorInvalidValue;
  SwaPrefillMma<true, true, false>
      <<<dim3(8, (3 * p.tokens + 63) / 64), 128, 0, static_cast<cudaStream_t>(stream)>>>(p, table,
                                                                                         rel_scale);
  return cudaGetLastError();
}

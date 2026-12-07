#include <math_constants.h>

#include <algorithm>
#include <type_traits>

#include "attn_nvfp4_common.cuh"
#include "attn_scalar.cuh"
#include "dense_prepare.cuh"

using namespace flint::attn_detail;

namespace {
// Decode partials store a base-two log peak and an unshifted NVFP4 numerator.
constexpr int kVerifySplits = 42;
constexpr int kArSplits = 42;
constexpr int kPrefillSplits = 4;

__device__ void StoreDecode(Nvfp4AttentionParams p, int splits, int query, int channel, float peak,
                            float denom, float acc) {
  if (splits == 1) {
    Put(p.y, query * 128 + channel, acc * (kNvfp4InvScaleShift / denom));
  } else {
    float* dst = p.scores + (blockIdx.z * p.tokens * 24 + query) * FLINT_ATTENTION_PARTIAL;
    if (!channel) {
      dst[0] = peak;
      dst[1] = denom;
    }
    dst[2 + channel] = acc;
  }
}

template <bool Prepare = false>
__global__ void CombineNvfp4(Nvfp4AttentionParams p, int limit, DenseAttentionInput dst = {}) {
  int splits = LiveSplits(p, Position(p.position, p.d_pos, p.pos_offset), limit);
  if (splits == 1) {
    if constexpr (Prepare)
      if (threadIdx.x < 32)
        flint::dense::PrepareCombined(dst, static_cast<const B*>(p.y) + blockIdx.x * 128,
                                      blockIdx.x);
    return;
  }
  __shared__ float weight[64], factor;
  int c = threadIdx.x, query = blockIdx.x;
  const int stride = p.tokens * 24 * FLINT_ATTENTION_PARTIAL;
  const float* part = p.scores + query * FLINT_ATTENTION_PARTIAL;
  if (c < 32) {
    float peak = c < splits ? part[c * stride] : -CUDART_INF_F;
    float upper = c + 32 < splits ? part[(c + 32) * stride] : -CUDART_INF_F;
    float largest = fmaxf(peak, upper);
#pragma unroll
    for (int d = 16; d; d /= 2) largest = fmaxf(largest, __shfl_xor_sync(~0u, largest, d));
    weight[c] = exp2f(peak - largest);
    float sum = c < splits ? part[c * stride + 1] * weight[c] : 0.f;
    if (c + 32 < splits) {
      weight[c + 32] = exp2f(upper - largest);
      sum = fmaf(part[(c + 32) * stride + 1], weight[c + 32], sum);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(~0u, sum, d);
    if (!c) factor = kNvfp4InvScaleShift / sum;
  }
  __syncthreads();
  float sum = 0;
  for (int s = 0; s < splits; ++s) sum = fmaf(weight[s], part[s * stride + 2 + c], sum);
  if constexpr (Prepare) {
    __shared__ B head[128];
    head[c] = __float2bfloat16_rn(sum * factor);
    __syncthreads();
    if (c < 32) flint::dense::PrepareCombined(dst, head, query);
  } else {
    Put(p.y, query * 128 + c, sum * factor);
  }
}

// A warp reads four consecutive channels per lane and reuses each K/V pair for three heads.
__global__ void Nvfp4DecodeT1(Nvfp4AttentionParams p) {
  constexpr int warps = 8;
  __shared__ union {
    PackedTile tile[2];
    struct {
      float value[warps][3][128];
      float peak[warps][3], denom[warps][3];
    } part;
  } shared;
  auto& part = shared.part;
  int pos = Position(p.position, p.d_pos, p.pos_offset);
  int splits = ActiveSplits(pos + 1, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, head = blockIdx.x;
  float q[3][4], acc[3][4]{}, peak[3], denom[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    int query = head * 3 + h;
    peak[h] = !warp && !split ? Get(p.sink, query) * kLog2e : -CUDART_INF_F;
    denom[h] = !warp && !split ? 1.f : 0.f;
    // A lane owns four adjacent BF16 channels. One vector load fills the
    // sector instead of issuing four strided scalar loads for the same head.
    uint2 packed = *(static_cast<const uint2*>(p.q) + query * 32 + lane);
    q[h][0] = __uint_as_float(packed.x << 16);
    q[h][1] = __uint_as_float(packed.x & 0xffff0000u);
    q[h][2] = __uint_as_float(packed.y << 16);
    q[h][3] = __uint_as_float(packed.y & 0xffff0000u);
  }
  auto load = [&](const PackedRows& data, const uint8_t scales[64][8], int row, float (&out)[4]) {
    unsigned word = *reinterpret_cast<const uint16_t*>(data.at(row, lane * 2));
    unsigned scale = ScalePair(scales[row][lane / 4]);
    float2 a = UnpackHalf(HalfDequant(word, scale)), b = UnpackHalf(HalfDequant(word >> 8, scale));
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
  };
  int start = split * 64, stride = splits * 64, stage = 0;
  StageTile<256>(shared.tile[0], p, start, pos + 1);
  auto attend = [&](auto near, int stop) {
    for (; start < stop; start += stride, stage ^= 1) {
      if (start + stride <= pos)
        StageTile<256>(shared.tile[stage ^ 1], p, start + stride, pos + 1);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      const PackedTile& t = shared.tile[stage];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int row = j * 8 + warp, key = start + row;
        if constexpr (decltype(near)::value) {
          if (key > pos) break;
        }
        float k[4], v[4];
        load(t.k, t.sk, row, k);
        load(t.v, t.sv, row, v);
#pragma unroll
        for (int h = 0; h < 3; ++h) {
          float dot = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i) dot = fmaf(q[h][i], k[i], dot);
#pragma unroll
          for (int d = 16; d; d /= 2) dot += __shfl_xor_sync(~0u, dot, d);
          float score = dot * kDotScale;
          if constexpr (decltype(near)::value)
            if (pos - key < 1024) score += Get(p.rel, (head * 3 + h) * 1024 + pos - key) * kLog2e;
          float next = fmaxf(peak[h], score), old = exp2f(peak[h] - next), w = exp2f(score - next);
          denom[h] = fmaf(denom[h], old, w);
          peak[h] = next;
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[h][i] = fmaf(w, v[i], acc[h][i] * old);
        }
      }
      __syncthreads();
    }
  };
  attend(std::false_type{}, pos - 1023 - 63);
  attend(std::true_type{}, pos + 1);
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    if (!lane) {
      part.peak[warp][h] = peak[h];
      part.denom[warp][h] = denom[h];
    }
    reinterpret_cast<float4*>(part.value[warp][h])[lane] =
        make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 3 * 128; i += blockDim.x) {
    int h = i / 128, c = i % 128;
    float largest = part.peak[0][h], sum = 0, value = 0;
#pragma unroll
    for (int w = 1; w < warps; ++w) largest = fmaxf(largest, part.peak[w][h]);
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      float f = exp2f(part.peak[w][h] - largest);
      sum = fmaf(f, part.denom[w][h], sum);
      value = fmaf(f, part.value[w][h][c], value);
    }
    StoreDecode(p, splits, head * 3 + h, c, largest, sum, value);
  }
}

// Warp (q, k) owns 16 GQA rows and 32 keys. In an m16n8 accumulator each
// quad holds two rows eight apart, with a pair of adjacent columns per lane.
// These same score registers supply the A fragments of the two PV products.
template <bool Tree>
__global__ __maxnreg__(128) void Nvfp4DecodeMma(Nvfp4AttentionParams p) {
  // Once both stages drain, reuse their storage to merge the second key half.
  __shared__ union {
    PackedTile stage[2];
    struct {
      float2 value[16][2][64];
      float peak[32], denom[32];
    } merge;
  } sm;
  int base = Position(p.position, p.d_pos, p.pos_offset), length = base + p.tokens;
  int splits = ActiveSplits(length, gridDim.z), split = blockIdx.z;
  if (split >= splits) return;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
  int row = (warp % 2) * 16 + group, half = warp / 2;
  // Three 8-row panels hold the 24 real rows. The fourth panel of the MMA
  // shape never contributes to output; reusing panel one there costs no storage.
  __shared__ uint2 qpanel[8][3][32];

  if (warp < 3) {
    int qr = warp * 8 + group, query = QueryIndex(qr);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint2 q{};
      if (qr < p.tokens * 3) {
        const auto* input = static_cast<const __nv_bfloat162*>(p.q) + query * 64 + k * 8 + pair;
        float2 a = __bfloat1622float2(input[0]), b = __bfloat1622float2(input[4]);
        q = make_uint2(HalfPair(a.x, a.y), HalfPair(b.x, b.y));
      }
      qpanel[k][warp][lane] = q;
    }
  }
  float peak[2], denom[2];
  FragC acc[16]{};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    bool sink = !split && !half && row + r * 8 < p.tokens * 3;
    peak[r] = sink ? Get(p.sink, QueryIndex(row + r * 8)) * kLog2e : -CUDART_INF_F;
    denom[r] = sink ? 1.f : 0.f;
  }
  int start = split * 64, stride = splits * 64, stage = 0;
  StageTile<128>(sm.stage[0], p, start, length);
  auto tiles = [&](auto near, int end) {
    for (; start < end; start += stride, stage ^= 1) {
      // An empty commit for the final iteration preserves the wait_group 1 invariant.
      if (start + stride + 64 <= length)
        StageTile<128, true>(sm.stage[stage ^ 1], p, start + stride, length);
      else if (start + stride < length)
        StageTile<128, false>(sm.stage[stage ^ 1], p, start + stride, length);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      auto& t = sm.stage[stage];
      FragC scores[4]{};
#pragma unroll 1
      for (int kp = 0; kp < 4; ++kp) {
        const int k0 = kp * 2, k1 = k0 + 1;
        uint2 a0 = qpanel[k0][2 * (warp % 2)][lane], b0 = qpanel[k0][1][lane];
        uint2 a1 = qpanel[k1][2 * (warp % 2)][lane], b1 = qpanel[k1][1][lane];
        FragA q0{{a0.x, b0.x, a0.y, b0.y}};
        FragA q1{{a1.x, b1.x, a1.y, b1.y}};
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          int key = half * 32 + n * 8 + group;
          unsigned sp = ScaleTwo(*reinterpret_cast<const uint16_t*>(&t.sk[key][k0]));
          unsigned s0 = __byte_perm(sp, sp, 0x1010u);
          unsigned s1 = __byte_perm(sp, sp, 0x3232u);
          FragB kb0, kb1;
          KeyFragmentPair(t, key, kp, pair, s0, s1, kb0, kb1);
          Mma(scores[n], q0, kb0);
          Mma(scores[n], q1, kb1);
        }
      }
      float old[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        int qr = row + r * 8;
        float next = peak[r];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& s = scores[n].x[2 * r + j];
            s *= kDotScale;
            if constexpr (decltype(near)::value) {
              int key = start + half * 32 + n * 8 + pair * 2 + j;
              if constexpr (!Tree) {
                int dist = base + qr / 3 - key;
                if (dist < 0 || qr >= p.tokens * 3)
                  s = -CUDART_INF_F;
                else if (dist < 1024)
                  s += Get(p.rel, QueryIndex(qr) * 1024 + dist) * kLog2e;
              } else {
                int tok = qr / 3;
                int qd = qr < p.tokens * 3 ? int(__ldg(&p.tree->depth[tok])) : tok;
                int dist = base + qd - key;
                bool masked = qr >= p.tokens * 3 || key >= length || dist < 0;
                if (key >= base && key < length) {
                  int k_tok = key - base;
                  masked = qr >= p.tokens * 3 || !((__ldg(&p.tree->mask[tok]) >> k_tok) & 1u);
                  dist = qd - int(__ldg(&p.tree->depth[k_tok]));
                }
                if (masked)
                  s = -CUDART_INF_F;
                else if (dist < 1024)
                  s += Get(p.rel, QueryIndex(qr) * 1024 + dist) * kLog2e;
              }
            }
            next = fmaxf(next, s);
          }
        }
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 1));
        next = fmaxf(next, __shfl_xor_sync(~0u, next, 2));
        // An entirely masked half has zero mass, including in a partial final tile.
        float safe = next == -CUDART_INF_F ? 0.f : next;
        old[r] = exp2f(peak[r] - safe);
        peak[r] = next;
        float sum = 0;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& w = scores[n].x[2 * r + j];
            w = exp2f(w - safe);
            sum += w;
          }
        }
        sum += __shfl_xor_sync(~0u, sum, 1);
        sum += __shfl_xor_sync(~0u, sum, 2);
        denom[r] = fmaf(denom[r], old[r], sum);
      }
      FragA prob[2];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto* v = scores[k * 2 + i / 2].x + 2 * (i % 2);
          prob[k].x[i] = HalfPair(0.25f * v[0], 0.25f * v[1]);
        }
      AccumulatePV(acc, prob, t, half * 32, pair, group, old);
      __syncthreads();
    }
  };
  tiles(std::false_type{}, base - 1023 - 63);
  tiles(std::true_type{}, length);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    if (half) {
      if (!pair) {
        sm.merge.peak[qr] = peak[r];
        sm.merge.denom[qr] = denom[r];
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
        sm.merge.value[n][r][threadIdx.x % 64] = make_float2(acc[n].x[r * 2], acc[n].x[r * 2 + 1]);
    }
  }
  __syncthreads();
  if (half) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int qr = row + r * 8;
    if (qr >= p.tokens * 3) continue;
    float other_peak = sm.merge.peak[qr];
    float largest = fmaxf(peak[r], other_peak);
    float safe = largest == -CUDART_INF_F ? 0.f : largest;
    float a = exp2f(peak[r] - safe), b = exp2f(other_peak - safe);
    float sum = denom[r] * a + sm.merge.denom[qr] * b;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      float2 other = sm.merge.value[n][r][threadIdx.x];
      float2 value =
          make_float2(acc[n].x[2 * r] * a + other.x * b, acc[n].x[2 * r + 1] * a + other.y * b);
      StorePair(p, splits, QueryIndex(qr), n * 8 + pair * 2, largest, sum, value);
    }
  }
}
}  // namespace

int flint_attention_nvfp4_splits(int tokens, int capacity) {
  int tiles = 1 + (capacity - 1) / 64;
  if (tokens <= 8) return std::min(tiles, tokens == 1 ? kArSplits : kVerifySplits);
  int qtiles = (3 * tokens + 63) / 64;
  int limit = qtiles >= 6 ? kPrefillSplits
                          : std::max(kPrefillSplits, std::min(8, (11 + qtiles - 1) / qtiles));
  return std::min(tiles, PrefillLimit(capacity - tokens, limit));
}

namespace {
int ForwardNvfp4(Nvfp4AttentionParams p, DenseAttentionInput dst, void* s,
                 const void* table = nullptr, const void* rel_scale = nullptr) {
  if (!p.q || !p.cache_k || !p.cache_v || !p.scale_k || !p.scale_v || !p.rel || !p.sink || !p.y ||
      p.tokens < 1 || p.capacity < 1 || p.position < 0 || p.position > p.capacity - p.tokens)
    return cudaErrorInvalidValue;
  int bound = p.tokens > 8 && !p.d_pos ? p.position + p.tokens : p.capacity;
  int splits = flint_attention_nvfp4_splits(p.tokens, bound);
  if (splits > 1 && !p.scores) return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(s);
  if (p.tokens > 8)
    LaunchNvfp4Prefill(p, splits, stream, table, rel_scale);
  else if (p.tokens == 1 && !p.match_batched_reductions)
    Nvfp4DecodeT1<<<dim3(8, 1, splits), 256, 0, stream>>>(p);
  else if (p.tree)
    Nvfp4DecodeMma<true><<<dim3(8, 1, splits), 128, 0, stream>>>(p);
  else
    Nvfp4DecodeMma<false><<<dim3(8, 1, splits), 128, 0, stream>>>(p);
  auto status = cudaGetLastError();
  if (status || splits == 1) return status;
  if (dst.fragments)
    CombineNvfp4<true><<<24 * p.tokens, 128, 0, stream>>>(p, splits, dst);
  else
    CombineNvfp4<false><<<24 * p.tokens, 128, 0, stream>>>(p, splits);
  return cudaGetLastError();
}
}  // namespace

int flint_attention_forward_nvfp4(Nvfp4AttentionParams p, void* stream) {
  return ForwardNvfp4(p, {}, stream);
}
int flint_attention_verify_nvfp4_prepared(Nvfp4AttentionParams p, DenseAttentionInput dst,
                                          void* stream) {
  if (p.tokens != 8 || !p.scores || !dst.fragments || !dst.suh || !dst.gate)
    return cudaErrorInvalidValue;
  return ForwardNvfp4(p, dst, stream);
}

int flint_nvfp4_prefill_relative(Nvfp4AttentionParams p, const void* table, const void* rel_scale,
                                 void* stream) {
  if (p.tokens <= kMaxExactPrefillTokens || !table || !rel_scale) return cudaErrorInvalidValue;
  return ForwardNvfp4(p, {}, stream, table, rel_scale);
}

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cub/block/block_radix_sort.cuh>

#include "attention_ops.h"
#include "common/splitmix64.h"
#include "dflash2_ops.h"
#include "row_reduction.cuh"

namespace {
using B = __nv_bfloat16;
__device__ float read(const void* p, size_t i) {
  return __bfloat162float(static_cast<const B*>(p)[i]);
}
__device__ void write(void* p, size_t i, float x) {
  static_cast<B*>(p)[i] = __float2bfloat16_rn(x);
}
__device__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__global__ void Embed(const void* e, const void* norm, void* out, const int32_t* d_anchor) {
  int anchor = blockIdx.x ? 200056 : *d_anchor;
  __shared__ float buf[512];
  int t = blockIdx.x;
  auto value = [&](int i) { return read(e, anchor * 2304 + i); };
  float inv = flint::row::InvRms(2304, value, buf);
  for (int i = threadIdx.x; i < 2304; i += blockDim.x)
    write(out, t * 2304 + i, value(i) * inv * read(norm, i));
}
__global__ void Rope(void* x, const void* w, int heads, int pos, const int32_t* d_pos) {
  if (d_pos) pos = *d_pos;
  __shared__ float buf[32];
  int base = blockIdx.x * 128;
  float inv = flint::row::InvRms(128, [&](int i) { return read(x, base + i); }, buf);
  for (int i = threadIdx.x; i < 64; i += 32) {
    float a = round_bf(read(x, base + i) * inv * read(w, i));
    float b = round_bf(read(x, base + 64 + i) * inv * read(w, 64 + i));
    float phase = (pos + int(blockIdx.x) / heads) * (1.f / powf(10000.f, float(i) / 64));
    float s, c;
    sincosf(phase, &s, &c);
    write(x, base + i, __fmul_rn(a, c) - __fmul_rn(b, s));
    write(x, base + i + 64, __fmul_rn(b, c) + __fmul_rn(a, s));
  }
}
__global__ void WriteKv(DraftKv cache, const B* k, const B* v, int pos, const int32_t* d_pos) {
  if (d_pos) pos = *d_pos;
  int t = blockIdx.x, slot = (pos + t) % cache.capacity;
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    static_cast<B*>(cache.k)[slot * 1024 + i] = k[t * 1024 + i];
    static_cast<B*>(cache.v)[slot * 1024 + i] = v[t * 1024 + i];
  }
}
__global__ void Binary(void* x, const void* y, int count, bool silu) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float a = read(x, i), b = read(y, i);
    write(x, i, silu ? (a / (1.f + expf(-a))) * b : a + b);
  }
}
}  // namespace
int flint_dflash2_embed_block(const void* embed, const void* norm, void* block, void* stream,
                              const int32_t* d_anchor) {
  Embed<<<8, 512, 0, static_cast<cudaStream_t>(stream)>>>(embed, norm, block, d_anchor);
  return cudaGetLastError();
}
int flint_dflash2_qk_norm_rope(void* x, const void* norm, int rows, int heads, int position,
                               void* stream, const int32_t* d_pos) {
  Rope<<<rows * heads, 32, 0, static_cast<cudaStream_t>(stream)>>>(x, norm, heads, position, d_pos);
  return cudaGetLastError();
}
int flint_dflash2_kv_write(DraftKv cache, const void* k, const void* v, int rows, int pos,
                           void* stream, const int32_t* d_pos) {
  WriteKv<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      cache, static_cast<const B*>(k), static_cast<const B*>(v), pos, d_pos);
  return cudaGetLastError();
}
int flint_dflash2_block_attention(DraftKv cache, const void* q, void* out, float* scores,
                                  size_t workspace_bytes, int ctx, void* stream,
                                  const int32_t* d_ctx) {
  constexpr size_t split_bytes = 8 * 32 * FLINT_ATTENTION_PARTIAL * sizeof(float);
  int splits = 16;
  size_t bytes = splits * split_bytes;
  if (d_ctx && (!scores || bytes > workspace_bytes)) return cudaErrorInvalidValue;
  if (!scores || bytes > workspace_bytes) splits = 1;
  AttentionParams p{q, cache.k, cache.v, nullptr, nullptr, out, scores, 8, ctx, cache.capacity};
  p.d_pos = d_ctx;
  p.sliding = 1;
  return flint_bidirectional_attention(p, 0, splits, stream);
}
int flint_dflash2_silu_mul(void* gate, const void* up, int count, void* stream) {
  Binary<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(gate, up, count, true);
  return cudaGetLastError();
}
int flint_dflash2_add_bf16(void* x, const void* y, int count, void* stream) {
  Binary<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, y, count, false);
  return cudaGetLastError();
}

namespace {
__global__ void GroupedConv(const B* input, const B* delta, const B* base, int side, B* output) {
  int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 2304) return;
  int group = c / 16;
  int b = side * 2 * 2304 + c, d = (row * 4 + side * 2) * 144 + group;
  float current = float(base[b]) + float(delta[d]);
  float y = current * float(input[row * 2304 + c]);
  if (row)
    y += (float(base[b + 2304]) + float(delta[d + 144])) * float(input[(row - 1) * 2304 + c]);
  output[row * 2304 + c] = __float2bfloat16_rn(y);
}

// Each tile emits its best 16. Packed keys order BF16 values and then inverted IDs.
constexpr int kTileSize = 1024, kVocab = 200058;
static_assert(kVocab < (1 << 18) && kTileSize == 1024);
constexpr int kFirstTiles = (kVocab + kTileSize - 1) / kTileSize;
constexpr int kMergeTiles = (kFirstTiles * kSelectorTopK + kTileSize - 1) / kTileSize;
// Within a 1024-row tile, ten ID bits suffice to break even exact BF16 ties.
__global__ void TopTilesLocal(const B* logits, uint64_t* output) {
  using Sort = cub::BlockRadixSort<unsigned, 128, 8>;
  __shared__ typename Sort::TempStorage tmp;
  unsigned keys[8];
  int first = blockIdx.x * kTileSize;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int local = threadIdx.x + i * 128, col = first + local;
    unsigned key = 0;
    if (col < kVocab) {
      unsigned bits = __bfloat16_as_ushort(logits[blockIdx.y * kVocab + col]);
      if ((bits & 0x7fff) == 0) bits = 0;
      unsigned ordered = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
      key = (ordered << 10) | (1023 - local);
    }
    keys[i] = key;
  }
  Sort(tmp).SortDescendingBlockedToStriped(keys, 0, 26);
  if (threadIdx.x < 16) {
    unsigned id = first + 1023 - (keys[0] & 1023);
    output[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + threadIdx.x] =
        (uint64_t(keys[0] >> 10) << 18) | ((~id) & 0x3ffffu);
  }
}
// The next pass merges at most 64 sorted tile lists. Eighteen ID bits cover
// the vocabulary, so the packed ordering key uses 34 significant bits.
__global__ void MergeTiles(const uint64_t* input, int width, uint64_t* output) {
  using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
  __shared__ typename Sort::TempStorage tmp;
  uint64_t keys[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int col = blockIdx.x * kTileSize + threadIdx.x + 128 * i;
    keys[i] = col < width ? input[blockIdx.y * width + col] : 0;
  }
  Sort(tmp).SortDescendingBlockedToStriped(keys, 0, 34);
  if (threadIdx.x < 16) output[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + threadIdx.x] = keys[0];
}
__device__ uint64_t MergeSorted16(const uint64_t* lists) {
  int lane = threadIdx.x % 32;
  uint64_t v = lists[lane < 16 ? lane : 47 - lane];
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    uint64_t peer = __shfl_xor_sync(~0u, v, stride);
    v = (lane & stride) ? min(v, peer) : max(v, peer);
  }
  return v;
}
__global__ void TopWarp(const B* logits, const uint64_t* input, ForwardDraftResult* result,
                        float* unary) {
  static_assert(kMergeTiles == 4);
  int t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __shared__ uint64_t winners[32];
  uint64_t v = MergeSorted16(input + t * 64 + warp * 32);
  if (lane < 16) winners[warp * 16 + lane] = v;
  __syncthreads();
  if (!warp) {
    v = MergeSorted16(winners);
    if (lane < 16) {
      int id = (~uint32_t(v)) & 0x3ffffu;
      result->candidate_ids[t * 16 + lane] = id;
      unary[t * 16 + lane] = float(logits[t * kVocab + id]);
    }
  }
}
__global__ void Edges(const B* proj, const B* a, const B* b, const ForwardDraftSpec* spec,
                      const ForwardDraftResult* result, const float* unary, float* scores) {
  int e = blockIdx.z, p = blockIdx.y, c = blockIdx.x, lane = threadIdx.x;
  int index = (e * 16 + p) * 16 + c;
  if (!e && p) {
    if (!lane) scores[index] = 0;
    return;
  }
  int prev = e ? result->candidate_ids[(e - 1) * 16 + p] : spec->anchor;
  int next = result->candidate_ids[e * 16 + c];
  float dot = 0;
  for (int j = lane; j < 256; j += 32)
    dot += float(a[prev * 256 + j]) * float(proj[e * 256 + j]) * float(b[next * 256 + j]);
  for (int d = 16; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d);
  if (!lane) scores[index] = 30.f * tanhf((unary[e * 16 + c] + dot) / 30.f);
}
__global__ void Walk(const ForwardDraftSpec* spec, const float* scores, ForwardDraftResult* result,
                     SpecTreeMeta* tree) {
  int lane = threadIdx.x;
  if (!tree || spec->temperature > 0) {
    if (lane) return;
    int prev = 0;
    uint64_t seed = spec->seed;
    for (int e = 0; e < 7; ++e) {
      auto row = scores + (e * 16 + prev) * 16;
      auto probs = result->q_probs + e * 16;
      int best = 0;
      for (int c = 1; c < 16; ++c)
        if (row[c] > row[best]) best = c;
      if (spec->temperature > 0) {
        double sum = 0;
        for (int c = 0; c < 16; ++c) {
          probs[c] = expf((row[c] - row[best]) / spec->temperature);
          sum += probs[c];
        }
        double mass = 0;
        for (int c = 0; c < 16; ++c) {
          probs[c] = float(probs[c] / sum);
          mass += probs[c];
        }
        double draw = flint::SplitMixUniform(seed) * mass;
        best = 0;
        for (int c = 0; c < 16; ++c) {
          if (probs[c] > 0) best = c;
          if ((draw -= probs[c]) < 0) break;
        }
      } else
        for (int c = 0; c < 16; ++c) probs[c] = c == best;
      prev = best;
      result->draft_ids[e] = result->candidate_ids[e * 16 + best];
    }
    if (tree) {
      for (int t = 0; t < 8; ++t) {
        tree->parent[t] = int8_t(t - 1);
        tree->depth[t] = int8_t(t);
        tree->mask[t] = uint8_t((1u << (t + 1)) - 1u);
        tree->anc[t][0] = int8_t(t - 3);
        tree->anc[t][1] = int8_t(t - 2);
        tree->anc[t][2] = int8_t(t - 1);
      }
      tree->is_linear = 1;
    }
    return;
  }
  // Best-First Tree expansion over DFlash 2's 7x16x16 transition score graph (greedy).
  constexpr float kTreeInvTemp = 1.f / 1.2f;
  __shared__ float fprob[7][16];
  __shared__ int8_t fedge[7];
  __shared__ uint8_t fused[7][16];
  if (lane < 7) fedge[lane] = -1;
  if (lane < 16) {
#pragma unroll
    for (int u = 0; u < 7; ++u) fused[u][lane] = 0;
  }
  if (!lane) {
    tree->parent[0] = -1;
    tree->depth[0] = 0;
    tree->mask[0] = 1;
    tree->anc[0][0] = -3;
    tree->anc[0][1] = -2;
    tree->anc[0][2] = -1;
  }
  auto expand_row = [&](int slot, int edge, int prev_cand, float parent_prob) {
    float val = lane < 16 ? scores[(edge * 16 + prev_cand) * 16 + lane] * kTreeInvTemp : -1e30f;
    float mx = val;
#pragma unroll
    for (int d = 8; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    float w = lane < 16 ? expf(val - mx) : 0.f;
    float sum = w;
#pragma unroll
    for (int d = 8; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (lane < 16) fprob[slot][lane] = parent_prob * (w / sum);
    if (!lane) fedge[slot] = int8_t(edge);
    __syncwarp();
  };
  expand_row(0, 0, 0, 1.f);
  int linear = 1;
  for (int t = 1; t < 8; ++t) {
    float best_p = -1.f;
    int best_u = 0;
    if (lane < 16) {
      for (int u = 0; u < t; ++u) {
        if (fedge[u] >= 0 && !fused[u][lane]) {
          float p = fprob[u][lane];
          if (p > best_p) {
            best_p = p;
            best_u = u;
          }
        }
      }
    }
    int best_c = lane;
#pragma unroll
    for (int d = 8; d; d >>= 1) {
      float op = __shfl_xor_sync(0xffffffff, best_p, d);
      int ou = __shfl_xor_sync(0xffffffff, best_u, d);
      int oc = __shfl_xor_sync(0xffffffff, best_c, d);
      if (op > best_p || (op == best_p && (ou < best_u || (ou == best_u && oc < best_c)))) {
        best_p = op;
        best_u = ou;
        best_c = oc;
      }
    }
    best_p = __shfl_sync(0xffffffff, best_p, 0);
    best_u = __shfl_sync(0xffffffff, best_u, 0);
    best_c = __shfl_sync(0xffffffff, best_c, 0);
    int e = fedge[best_u];
    if (!lane) {
      fused[best_u][best_c] = 1;
      result->draft_ids[t - 1] = result->candidate_ids[e * 16 + best_c];
      tree->parent[t] = int8_t(best_u);
      tree->depth[t] = int8_t(e + 1);
      tree->mask[t] = tree->mask[best_u] | uint8_t(1u << t);
      tree->anc[t][2] = int8_t(best_u);
      tree->anc[t][1] = tree->anc[best_u][2];
      tree->anc[t][0] = tree->anc[best_u][1];
      if (best_u != t - 1) linear = 0;
    }
    __syncwarp();
    if (t < 7 && e + 1 < 7) expand_row(t, e + 1, best_c, best_p);
  }
  if (!lane) tree->is_linear = uint8_t(linear);
}
}  // namespace

int flint_dflash2_conv(const void* input, const void* delta, const void* base, int side,
                       void* output, void* stream) {
  GroupedConv<<<dim3(9, 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const B*>(input), static_cast<const B*>(delta), static_cast<const B*>(base), side,
      static_cast<B*>(output));
  return cudaGetLastError();
}
size_t flint_dflash2_topk_scratch_words() {
  return kDraftTokens * kSelectorTopK * (kFirstTiles + kMergeTiles);
}
int flint_dflash2_select(const void* logits, const void* projected, const void* predecessor,
                         const void* successor, const ForwardDraftSpec* spec,
                         ForwardDraftResult* result, uint64_t* scratch, float* unary, float* scores,
                         void* stream, SpecTreeMeta* tree) {
  auto s = static_cast<cudaStream_t>(stream);
  auto stage2 = scratch + kDraftTokens * kFirstTiles * kSelectorTopK;
  auto raw = static_cast<const B*>(logits);
  TopTilesLocal<<<dim3(kFirstTiles, kDraftTokens), 128, 0, s>>>(raw, scratch);
  MergeTiles<<<dim3(kMergeTiles, kDraftTokens), 128, 0, s>>>(scratch, kFirstTiles * kSelectorTopK,
                                                             stage2);
  TopWarp<<<7, 64, 0, s>>>(raw, stage2, result, unary);
  Edges<<<dim3(16, 16, 7), 32, 0, s>>>(
      static_cast<const B*>(projected), static_cast<const B*>(predecessor),
      static_cast<const B*>(successor), spec, result, unary, scores);
  Walk<<<1, 32, 0, s>>>(spec, scores, result, tree);
  return cudaGetLastError();
}

int flint_dflash2_edges_walk(const void* projected, const void* predecessor, const void* successor,
                             const ForwardDraftSpec* spec, ForwardDraftResult* result,
                             const float* unary, float* scores, void* stream, SpecTreeMeta* tree) {
  auto s = static_cast<cudaStream_t>(stream);
  Edges<<<dim3(16, 16, 7), 32, 0, s>>>(
      static_cast<const B*>(projected), static_cast<const B*>(predecessor),
      static_cast<const B*>(successor), spec, result, unary, scores);
  Walk<<<1, 32, 0, s>>>(spec, scores, result, tree);
  return cudaGetLastError();
}

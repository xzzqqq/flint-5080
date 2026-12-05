#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/cuda_check.h"
#include "loader/model_constants.h"
namespace flint {
inline constexpr int kNvfp4BlockTokens = 64;
inline constexpr int kNvfp4BlockSize = 16;
inline constexpr float kNvfp4ScaleShift = 16.0f;
inline constexpr float kNvfp4InvScaleShift = 0.0625f;
inline constexpr size_t kNvfp4DataBytesPerToken = model::kKvDim / 2;
inline constexpr size_t kNvfp4ScaleBytesPerToken = model::kKvDim / kNvfp4BlockSize;

inline constexpr size_t Nvfp4PlaneBytes(uint32_t capacity, size_t bytes_per_token) {
  size_t blocks = (size_t(capacity) + kNvfp4BlockTokens - 1) / kNvfp4BlockTokens;
  return blocks * kNvfp4BlockTokens * bytes_per_token;
}
inline constexpr size_t Nvfp4FullVisitBytes(uint32_t capacity) {
  return 2 * (Nvfp4PlaneBytes(capacity, kNvfp4DataBytesPerToken) +
              Nvfp4PlaneBytes(capacity, kNvfp4ScaleBytesPerToken));
}
inline constexpr uint32_t kHostKvBlockTokens = 256;
inline constexpr size_t HostKvBlockBytes(FlintKvFormat fmt) {
  return model::kNumFullVisits * (fmt == FLINT_KV_NVFP4
                                      ? Nvfp4FullVisitBytes(kHostKvBlockTokens)
                                      : 2 * kHostKvBlockTokens * model::kKvDim * sizeof(uint16_t));
}

struct KvArenaSizes {
  size_t swa, per_token, kv_conv, sublayer_conv, draft_swa;
  FlintKvFormat full_kv_format = FLINT_KV_BF16;
  size_t FullBytes(uint32_t tokens) const {
    size_t packed = model::kNumFullVisits * Nvfp4FullVisitBytes(tokens);
    // BF16 arenas may also back an NVFP4 view during teacher forcing. For
    // fewer than 18 tokens one padded NVFP4 block is the larger allocation.
    return full_kv_format == FLINT_KV_NVFP4 ? packed : std::max(packed, tokens * per_token);
  }
  size_t Fixed() const { return swa + kv_conv + sublayer_conv + draft_swa; }
};
inline KvArenaSizes ComputeKvArenaSizes(const ModelConfig& c, bool with_draft = false,
                                        FlintKvFormat full_kv_format = FLINT_KV_BF16) {
  if (c.num_key_value_heads != model::kNumKvHeads || c.head_dim != model::kHeadDim ||
      c.hidden_size != model::kHiddenSize || c.sconv_kernel_size != model::kSconvKernelSize ||
      c.sliding_window_size != model::kSlidingWindow)
    throw std::invalid_argument("unsupported KV geometry");
  size_t channels = c.num_key_value_heads * c.head_dim;
  size_t kv_pair = 2 * channels * sizeof(uint16_t);
  size_t state = model::kNumLogicalVisits * 2 * (c.sconv_kernel_size - 1) * sizeof(float);
  if (with_draft && !c.has_draft) throw std::invalid_argument("missing Draft config");
  size_t draft_pair = with_draft ? kv_pair : 0;
  if (full_kv_format != FLINT_KV_BF16 && full_kv_format != FLINT_KV_NVFP4)
    throw std::invalid_argument("unsupported full KV format");
  size_t full_pair = full_kv_format == FLINT_KV_NVFP4
                         ? 2 * (kNvfp4DataBytesPerToken + kNvfp4ScaleBytesPerToken)
                         : kv_pair;
  return {
      model::kNumSwaVisits * c.sliding_window_size * kv_pair,
      model::kNumFullVisits * full_pair,
      state * channels,
      state * c.hidden_size,
      c.draft.num_hidden_layers * (c.draft.sliding_window_size + c.draft.block_size) * draft_pair,
      full_kv_format};
}

struct Nvfp4VisitPointers {
  uint8_t *k, *v, *scale_k, *scale_v;
  int capacity;
};
inline Nvfp4VisitPointers VisitFullKvNvfp4(void* full_kv_base, uint32_t capacity,
                                           uint32_t kv_slot_idx) {
  auto* k = static_cast<uint8_t*>(full_kv_base) + kv_slot_idx * Nvfp4FullVisitBytes(capacity);
  const size_t data = Nvfp4PlaneBytes(capacity, kNvfp4DataBytesPerToken);
  const size_t scales = Nvfp4PlaneBytes(capacity, kNvfp4ScaleBytesPerToken);
  return {k, k + data, k + 2 * data, k + 2 * data + scales, static_cast<int>(capacity)};
}

inline uint32_t FullKvStride(const KvStateArenaView& kv) {
  return kv.full_kv_visit_stride ? kv.full_kv_visit_stride : kv.max_full_seq_len;
}
inline Nvfp4VisitPointers VisitFullKvNvfp4(const KvStateArenaView& kv, uint32_t kv_slot_idx) {
  auto p = VisitFullKvNvfp4(kv.full_kv, FullKvStride(kv), kv_slot_idx);
  size_t offset = kv.full_kv_token_offset;
  return {p.k + offset * kNvfp4DataBytesPerToken, p.v + offset * kNvfp4DataBytesPerToken,
          p.scale_k + offset * kNvfp4ScaleBytesPerToken,
          p.scale_v + offset * kNvfp4ScaleBytesPerToken, static_cast<int>(kv.max_full_seq_len)};
}
struct KvVisitPointers {
  uint16_t *k, *v;
  int capacity;
};
inline KvVisitPointers VisitKvCache(const KvStateArenaView& kv, const VisitPlanEntry& visit) {
  if (visit.is_full_attention && kv.full_kv_format != FLINT_KV_BF16)
    throw std::invalid_argument("BF16 KV access requires a BF16 visit");
  auto capacity = visit.is_full_attention ? kv.max_full_seq_len : kv.swa_window;
  size_t plane =
      size_t(visit.is_full_attention ? FullKvStride(kv) : capacity) * kv.num_kv_heads * kv.head_dim;
  auto k = static_cast<uint16_t*>(visit.is_full_attention ? kv.full_kv : kv.swa_kv) +
           2 * visit.kv_slot_idx * plane;
  if (visit.is_full_attention) k += size_t(kv.full_kv_token_offset) * kv.num_kv_heads * kv.head_dim;
  return {k, k + plane, static_cast<int>(capacity)};
}
inline float* VisitKvConvState(const KvStateArenaView& kv, uint32_t visit_idx, uint32_t plane = 0) {
  return kv.kv_conv_state +
         (size_t(visit_idx) * 2 + plane) * kv.num_kv_heads * kv.head_dim * kv.conv_state_len;
}
inline float* VisitSublayerConvState(const KvStateArenaView& kv, uint32_t visit_idx,
                                     uint32_t sublayer = 0) {
  return kv.sublayer_conv_state +
         (size_t(visit_idx) * 2 + sublayer) * kv.hidden_size * kv.conv_state_len;
}
// Packed prefix snapshots contain only fixed state. Full KV remains live in the arena.
inline std::array<std::pair<void*, size_t>, 4> FixedKvRegions(const KvStateArenaView& kv,
                                                              const KvArenaSizes& sizes) {
  return {{{kv.swa_kv, sizes.swa},
           {kv.kv_conv_state, sizes.kv_conv},
           {kv.sublayer_conv_state, sizes.sublayer_conv},
           {kv.draft_swa_kv, sizes.draft_swa}}};
}

inline void ZeroFixedKv(const KvStateArenaView& kv, const KvArenaSizes& sizes,
                        cudaStream_t stream) {
  for (auto [dst, bytes] : FixedKvRegions(kv, sizes)) {
    if (bytes) CheckCuda(cudaMemsetAsync(dst, 0, bytes, stream), "zero fixed KV state");
  }
}

inline void CopyFromFixedKv(void* snapshot_base, const KvStateArenaView& kv,
                            const KvArenaSizes& sizes, cudaMemcpyKind kind, cudaStream_t stream) {
  auto* dst = static_cast<std::byte*>(snapshot_base);
  for (auto [src, bytes] : FixedKvRegions(kv, sizes)) {
    if (!bytes) continue;
    CheckCuda(cudaMemcpyAsync(dst, src, bytes, kind, stream), "save prefix snapshot");
    dst += bytes;
  }
}

inline void CopyToFixedKv(const KvStateArenaView& kv, const void* snapshot_base,
                          const KvArenaSizes& sizes, cudaMemcpyKind kind, cudaStream_t stream) {
  auto* src = static_cast<const std::byte*>(snapshot_base);
  for (auto [dst, bytes] : FixedKvRegions(kv, sizes)) {
    if (!bytes) continue;
    CheckCuda(cudaMemcpyAsync(dst, src, bytes, kind, stream), "restore prefix snapshot");
    src += bytes;
  }
}

inline void CopyFixedKvToSnapshot(void* dst, const KvStateArenaView& kv, const KvArenaSizes& sizes,
                                  cudaStream_t stream) {
  CopyFromFixedKv(dst, kv, sizes, cudaMemcpyDeviceToDevice, stream);
}
inline void CopySnapshotToFixedKv(const KvStateArenaView& kv, const void* src,
                                  const KvArenaSizes& sizes, cudaStream_t stream) {
  CopyToFixedKv(kv, src, sizes, cudaMemcpyDeviceToDevice, stream);
}
inline void CopyFixedKvToHost(void* dst, const KvStateArenaView& kv, const KvArenaSizes& sizes,
                              cudaStream_t stream) {
  CopyFromFixedKv(dst, kv, sizes, cudaMemcpyDeviceToHost, stream);
}
inline void CopyHostToFixedKv(const KvStateArenaView& kv, const void* src,
                              const KvArenaSizes& sizes, cudaStream_t stream) {
  CopyToFixedKv(kv, src, sizes, cudaMemcpyHostToDevice, stream);
}

enum class KvSliceKind : uint8_t { kKey, kValue, kKeyScale, kValueScale, kKvConv, kSublayerConv };
enum class KvSliceDType : uint8_t { kBF16, kF32, kU8 };

struct KvByteRange {
  size_t offset, bytes;
  KvSliceKind kind;
  KvSliceDType dtype;
};
inline std::vector<KvByteRange> VisitSnapshotRanges(const KvStateArenaView& kv,
                                                    const VisitPlanEntry& visit, size_t live_tokens,
                                                    size_t first_row = 0) {
  const size_t dim = size_t(kv.num_kv_heads) * kv.head_dim;
  const size_t capacity = visit.is_full_attention ? kv.max_full_seq_len : kv.swa_window;
  const bool packed = visit.is_full_attention && kv.full_kv_format == FLINT_KV_NVFP4;
  std::vector<KvByteRange> ranges;
  ranges.reserve(packed ? 6 : 4);
  auto add = [&](const void* p, size_t bytes, KvSliceKind kind, KvSliceDType dtype) {
    const auto offset =
        static_cast<const std::byte*>(p) - static_cast<const std::byte*>(kv.arena_base);
    ranges.push_back({size_t(offset), bytes, kind, dtype});
  };
  if (first_row > capacity) throw std::out_of_range("KV snapshot start");
  size_t first = first_row, end = first_row + std::min(live_tokens, capacity - first_row);
  if (packed) {
    // A partial token interval covers all eight heads of its boundary blocks.
    first = first_row / kNvfp4BlockTokens * kNvfp4BlockTokens;
    end = end == first_row ? first
                           : (end + kNvfp4BlockTokens - 1) / kNvfp4BlockTokens * kNvfp4BlockTokens;
  }
  auto plane = [&](const void* p, size_t stride, KvSliceKind kind, KvSliceDType dtype) {
    add(static_cast<const std::byte*>(p) + first * stride, (end - first) * stride, kind, dtype);
  };
  if (packed) {
    auto cache = VisitFullKvNvfp4(kv, visit.kv_slot_idx);
    plane(cache.k, kNvfp4DataBytesPerToken, KvSliceKind::kKey, KvSliceDType::kU8);
    plane(cache.v, kNvfp4DataBytesPerToken, KvSliceKind::kValue, KvSliceDType::kU8);
    plane(cache.scale_k, kNvfp4ScaleBytesPerToken, KvSliceKind::kKeyScale, KvSliceDType::kU8);
    plane(cache.scale_v, kNvfp4ScaleBytesPerToken, KvSliceKind::kValueScale, KvSliceDType::kU8);
  } else {
    auto cache = VisitKvCache(kv, visit);
    plane(cache.k, dim * sizeof(*cache.k), KvSliceKind::kKey, KvSliceDType::kBF16);
    plane(cache.v, dim * sizeof(*cache.v), KvSliceKind::kValue, KvSliceDType::kBF16);
  }
  add(VisitKvConvState(kv, visit.visit_idx), 2 * dim * kv.conv_state_len * sizeof(float),
      KvSliceKind::kKvConv, KvSliceDType::kF32);
  add(VisitSublayerConvState(kv, visit.visit_idx),
      2 * size_t(kv.hidden_size) * kv.conv_state_len * sizeof(float), KvSliceKind::kSublayerConv,
      KvSliceDType::kF32);
  return ranges;
}
}  // namespace flint

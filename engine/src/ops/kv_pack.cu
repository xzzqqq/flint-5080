#include <cuda_runtime.h>

#include "loader/kv_layout.h"
#include "ops/kv_pack_ops.h"

namespace {
using namespace flint::model;
constexpr unsigned kTokens = flint::kHostKvBlockTokens;
constexpr unsigned kGroup = flint::kNvfp4BlockTokens;
constexpr unsigned kThreads = 256;
template <bool Nvfp4>
constexpr unsigned kDataBytes = Nvfp4 ? flint::kNvfp4DataBytesPerToken : kKvDim * sizeof(uint16_t);
template <bool Nvfp4>
constexpr unsigned kScaleBytes = Nvfp4 ? flint::kNvfp4ScaleBytesPerToken : 0;
template <bool Nvfp4>
constexpr unsigned kVisitBytes = 2 * kTokens * (kDataBytes<Nvfp4> + kScaleBytes<Nvfp4>);

static_assert(kVisitBytes<true> * kNumFullVisits == flint::HostKvBlockBytes(FLINT_KV_NVFP4));
static_assert(kVisitBytes<false> * kNumFullVisits == flint::HostKvBlockBytes(FLINT_KV_BF16));

template <bool Unpack, class T>
__device__ void Transfer(T* arena, T* slab, bool valid) {
  if constexpr (Unpack) {
    if (valid) *arena = *slab;
  } else {
    *slab = valid ? *arena : T{};
  }
}

// One CTA copies one contiguous 4 KiB tile. Every plane is a multiple of 4 KiB.
template <bool Nvfp4, bool Unpack>
__global__ void CopyBlocks(uint4* full, uint4* packed, size_t stride, unsigned offset,
                           unsigned capacity, unsigned first) {
  constexpr unsigned data = kDataBytes<Nvfp4>;
  constexpr unsigned scale = kScaleBytes<Nvfp4>;
  unsigned visit = blockIdx.z, block = first + blockIdx.x;
  unsigned byte = (blockIdx.y * kThreads + threadIdx.x) * sizeof(uint4);
  unsigned plane_offset = 0, row_bytes = data;
  if (Nvfp4 && byte >= 2 * data * kTokens) {
    plane_offset = 2 * data;
    row_bytes = scale;
  }
  if (byte >= (plane_offset + row_bytes) * kTokens) plane_offset += row_bytes;
  auto* slab =
      packed +
      (size_t(blockIdx.x) * kNumFullVisits + visit) * (kVisitBytes<Nvfp4> / sizeof(uint4)) +
      byte / sizeof(uint4);
  byte -= plane_offset * kTokens;
  unsigned start = block * kTokens;
  unsigned valid = min(capacity - start, kTokens);
  size_t plane = stride * (visit * 2 * (data + scale) + plane_offset);
  size_t tile_offset = plane + (size_t(offset) + start) * row_bytes;
  // The last physical group is head-major. A scale vector contains two
  // 8-byte head rows, so an odd tail can split a vector.
  if (Nvfp4 && valid % kGroup && byte / (row_bytes * kGroup) == valid / kGroup) {
    for (unsigned half = 0; half < 2; ++half) {
      unsigned pos = byte + half * sizeof(uint2);
      unsigned token = (pos / (row_bytes / kNumKvHeads)) % kGroup;
      Transfer<Unpack>(reinterpret_cast<uint2*>(full) + (tile_offset + pos) / sizeof(uint2),
                       reinterpret_cast<uint2*>(slab) + half, token < valid % kGroup);
    }
  } else {
    bool active = byte < valid * row_bytes;
    if (active)
      Transfer<Unpack>(full + (tile_offset + byte) / sizeof(uint4), slab, true);
    else if (!Unpack)
      *slab = {};
  }
}

template <bool Unpack>
int Launch(const KvStateArenaView* kv, uint32_t first, uint32_t count, void* packed, void* stream) {
  if (!kv) return cudaErrorInvalidValue;
  if (!count) return cudaSuccess;
  size_t stride = flint::FullKvStride(*kv);
  size_t blocks = (size_t(kv->max_full_seq_len) + kTokens - 1) / kTokens;
  if (!packed || !kv->full_kv || reinterpret_cast<uintptr_t>(packed) % alignof(uint4) ||
      size_t(first) + count > blocks || kv->full_kv_token_offset % kGroup ||
      size_t(kv->full_kv_token_offset) + kv->max_full_seq_len > stride)
    return cudaErrorInvalidValue;
  auto* full = static_cast<uint4*>(kv->full_kv);
  auto* slab = static_cast<uint4*>(packed);
  auto s = static_cast<cudaStream_t>(stream);
  if (kv->full_kv_format == FLINT_KV_NVFP4) {
    stride = (stride + kGroup - 1) / kGroup * kGroup;
    constexpr unsigned tiles = kVisitBytes<true> / (kThreads * sizeof(uint4));
    CopyBlocks<true, Unpack><<<dim3(count, tiles, kNumFullVisits), kThreads, 0, s>>>(
        full, slab, stride, kv->full_kv_token_offset, kv->max_full_seq_len, first);
  } else if (kv->full_kv_format == FLINT_KV_BF16) {
    constexpr unsigned tiles = kVisitBytes<false> / (kThreads * sizeof(uint4));
    CopyBlocks<false, Unpack><<<dim3(count, tiles, kNumFullVisits), kThreads, 0, s>>>(
        full, slab, stride, kv->full_kv_token_offset, kv->max_full_seq_len, first);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
}  // namespace
extern "C" int flint_kv_pack_full_blocks(const KvStateArenaView* kv, uint32_t first, uint32_t count,
                                         void* dst, void* stream) {
  return Launch<false>(kv, first, count, dst, stream);
}
extern "C" int flint_kv_unpack_full_blocks(const KvStateArenaView* kv, uint32_t first,
                                           uint32_t count, const void* src, void* stream) {
  return Launch<true>(kv, first, count, const_cast<void*>(src), stream);
}

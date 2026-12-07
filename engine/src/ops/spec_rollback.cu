#include <cuda_bf16.h>

#include "spec_rollback.h"
namespace {
using B = __nv_bfloat16;
__global__ void SwapSlots(B* ring, B* backup, int pos, int count, int first, bool restore,
                          const int32_t* d_pos, const int32_t* d_accepted = nullptr,
                          const int32_t* d_error = nullptr) {
  if (d_error && int(blockIdx.x) < (*d_error == 0 ? *d_accepted + 1 : 0)) return;
  pos = d_pos ? *d_pos : pos;
  int plane = blockIdx.y, j = first + blockIdx.x;
  int slot = (pos + j) % 1024;
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    auto& live = ring[(plane * 1024 + slot) * 1024 + i];
    auto& saved = backup[(plane * count + j) * 1024 + i];
    if (restore)
      live = saved;
    else
      saved = live;
  }
}
template <typename V>
__global__ void Commit(const V* trace, V* state, int width, int count, int accepted,
                       const int32_t* d_accepted, const int32_t* d_error) {
  if (d_error) {
    accepted = *d_error == 0 ? *d_accepted + 1 : 0;
    if (accepted <= 0) return;
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int plane = blockIdx.y;
  if (i < 3 * width)
    state[plane * 3 * width + i] = trace[(plane * (3 + count) + accepted) * width + i];
}
}  // namespace

int flint_swa_kv_backup(void* ring, void* backup, int pos, int count, void* stream) {
  if (count < 1 || count > 8 || pos < 0) return cudaErrorInvalidValue;
  SwapSlots<<<dim3(count, 80), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(ring), static_cast<B*>(backup), pos, count, 0, false, nullptr);
  return cudaGetLastError();
}
int flint_swa_kv_backup_device(void* ring, void* backup, const int32_t* d_pos, int count,
                               void* stream) {
  if (!d_pos || count < 1 || count > 8) return cudaErrorInvalidValue;
  SwapSlots<<<dim3(count, 80), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(ring), static_cast<B*>(backup), 0, count, 0, false, d_pos);
  return cudaGetLastError();
}
int flint_swa_kv_restore(void* ring, void* backup, int pos, int count, int accepted, void* stream) {
  return flint_swa_kv_restore_range(ring, backup, pos, count, accepted, count, stream);
}
int flint_swa_kv_restore_range(void* ring, void* backup, int pos, int count, int first, int end,
                               void* stream) {
  if (count < 1 || count > 8 || pos < 0 || first < 0 || first > end || end > count)
    return cudaErrorInvalidValue;
  if (first == end) return cudaSuccess;
  SwapSlots<<<dim3(end - first, 80), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(ring), static_cast<B*>(backup), pos, count, first, true, nullptr);
  return cudaGetLastError();
}
int flint_swa_kv_restore_device(void* ring, void* backup, const int32_t* d_pos, int count,
                                const int32_t* d_accepted, const int32_t* d_error, void* stream) {
  if (!d_pos || !d_accepted || !d_error || count < 1 || count > 8) return cudaErrorInvalidValue;
  SwapSlots<<<dim3(count, 80), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(ring), static_cast<B*>(backup), 0, count, 0, true, d_pos, d_accepted,
      d_error);
  return cudaGetLastError();
}
namespace {
int CommitTrace(const float* trace, float* state, int planes, int channels, int count, int accepted,
                const int32_t* d_accepted, const int32_t* d_error, void* stream) {
  if (count < 1 || count > 8 || accepted < 0 || accepted > count || planes < 1 || channels < 1)
    return cudaErrorInvalidValue;
  int width = channels % 4 == 0 ? channels / 4 : channels;
  dim3 grid((3 * width + 255) / 256, planes);
  auto s = static_cast<cudaStream_t>(stream);
  if (channels % 4 == 0)
    Commit<<<grid, 256, 0, s>>>(reinterpret_cast<const float4*>(trace),
                                reinterpret_cast<float4*>(state), width, count, accepted,
                                d_accepted, d_error);
  else
    Commit<<<grid, 256, 0, s>>>(trace, state, width, count, accepted, d_accepted, d_error);
  return cudaGetLastError();
}

}  // namespace
int flint_sconv_commit_trace(const float* trace, float* state, int planes, int channels, int count,
                             int accepted, void* stream) {
  return CommitTrace(trace, state, planes, channels, count, accepted, nullptr, nullptr, stream);
}
int flint_sconv_commit_trace_device(const float* trace, float* state, int planes, int channels,
                                    int count, const int32_t* d_accepted, const int32_t* d_error,
                                    void* stream) {
  if (!d_accepted || !d_error) return cudaErrorInvalidValue;
  return CommitTrace(trace, state, planes, channels, count, 0, d_accepted, d_error, stream);
}

namespace {
__global__ void SwaCommitTree(B* ring, const B* backup, int count, const int32_t* d_pos,
                              const int32_t* d_accepted, const int32_t* d_error,
                              const SpecAcceptPath* path) {
  int committed = *d_error == 0 ? (*d_accepted + 1) : 0;
  if (committed >= count && path->is_linear) return;
  int pos = *d_pos, plane = blockIdx.x;
  auto* rplane = reinterpret_cast<uint4*>(ring + size_t(plane) * 1024 * 1024);
  const auto* bplane = reinterpret_cast<const uint4*>(backup + size_t(plane) * count * 1024);
  if (!path->is_linear && committed > 1) {
    for (int k = 1; k < committed; ++k) {
      int src_node = path->nodes[k];
      if (src_node != k) {
        int dst_slot = (pos + k) % 1024, src_slot = (pos + src_node) % 1024;
        if (threadIdx.x < 128)
          rplane[dst_slot * 128 + threadIdx.x] = rplane[src_slot * 128 + threadIdx.x];
      }
      __syncthreads();
    }
  }
  for (int k = committed; k < count; ++k) {
    int dst_slot = (pos + k) % 1024;
    if (threadIdx.x < 128) rplane[dst_slot * 128 + threadIdx.x] = bplane[k * 128 + threadIdx.x];
  }
}

__device__ inline size_t Nvfp4PackedHead(size_t slot, int head) {
  return ((slot / 64) * 8 + head) * 64 + slot % 64;
}

__global__ void FullNvfp4CommitTree(uint8_t* full_kv, size_t data_bytes, size_t scale_bytes,
                                    size_t visit_bytes, size_t token_offset, const int32_t* d_pos,
                                    const int32_t* d_accepted, const int32_t* d_error,
                                    const SpecAcceptPath* path) {
  if (*d_error != 0 || path->is_linear) return;
  int acc = *d_accepted;
  if (acc <= 0) return;
  int pos = *d_pos, visit = blockIdx.x, is_v = blockIdx.y;
  int head = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint8_t* base = full_kv + size_t(visit) * visit_bytes;
  uint8_t* data = base + (is_v ? data_bytes : 0) + token_offset * 512;
  uint8_t* scales = base + 2 * data_bytes + (is_v ? scale_bytes : 0) + token_offset * 64;
  for (int k = 1; k <= acc; ++k) {
    int src_node = path->nodes[k];
    if (src_node != k) {
      size_t dst_row = Nvfp4PackedHead(size_t(pos + k), head);
      size_t src_row = Nvfp4PackedHead(size_t(pos + src_node), head);
      if (lane < 16)
        reinterpret_cast<uint32_t*>(data)[dst_row * 16 + lane] =
            reinterpret_cast<const uint32_t*>(data)[src_row * 16 + lane];
      if (lane == 0)
        reinterpret_cast<uint2*>(scales)[dst_row] = reinterpret_cast<const uint2*>(scales)[src_row];
    }
    __syncthreads();
  }
}

__global__ void FullBf16CommitTree(B* full_kv, size_t visit_stride, size_t token_offset,
                                   const int32_t* d_pos, const int32_t* d_accepted,
                                   const int32_t* d_error, const SpecAcceptPath* path) {
  if (*d_error != 0 || path->is_linear) return;
  int acc = *d_accepted;
  if (acc <= 0) return;
  int pos = *d_pos, plane = blockIdx.x;
  auto* pbase =
      reinterpret_cast<uint4*>(full_kv + (size_t(plane) * visit_stride + token_offset) * 1024);
  for (int k = 1; k <= acc; ++k) {
    int src_node = path->nodes[k];
    if (src_node != k && threadIdx.x < 128)
      pbase[(size_t(pos + k)) * 128 + threadIdx.x] =
          pbase[(size_t(pos + src_node)) * 128 + threadIdx.x];
    __syncthreads();
  }
}

template <typename V>
__global__ void CommitTreeSconv(const V* trace, V* state, int width, int count,
                                const int32_t* d_error, const SpecAcceptPath* path) {
  if (*d_error != 0) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * width) return;
  int tap = i / width, col = i % width, plane = blockIdx.y;
  int src_row = 3 + int(path->final_anc[tap]);
  state[(plane * 3 + tap) * width + col] = trace[(plane * (3 + count) + src_row) * width + col];
}

template <typename V>
__global__ void CommitTreeSconvHost(const V* trace, V* state, int width, int count, int r0, int r1,
                                    int r2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * width) return;
  int tap = i / width, col = i % width, plane = blockIdx.y;
  int src_row = tap == 0 ? r0 : (tap == 1 ? r1 : r2);
  state[(plane * 3 + tap) * width + col] = trace[(plane * (3 + count) + src_row) * width + col];
}

__global__ void CompactTapsTree(const uint4* in, uint4* out, int count, const int32_t* d_accepted,
                                const int32_t* d_error, const SpecAcceptPath* path) {
  constexpr int kRowVecs = (4 * 2304 * 2) / 16;  // 1152 uint4 per row
  int committed = *d_error == 0 ? (*d_accepted + 1) : 0;
  int row = blockIdx.x;
  if (row >= count) return;
  int src = (row < committed && !path->is_linear) ? int(path->nodes[row]) : row;
  for (int i = threadIdx.x; i < kRowVecs; i += blockDim.x)
    out[row * kRowVecs + i] = in[src * kRowVecs + i];
}
}  // namespace

int flint_swa_kv_commit_tree_device(void* ring, void* backup, const int32_t* d_pos, int count,
                                    const int32_t* d_accepted, const int32_t* d_error,
                                    const SpecAcceptPath* path, void* stream) {
  if (!d_pos || !d_accepted || !d_error || !path || count < 1 || count > 8)
    return cudaErrorInvalidValue;
  SwaCommitTree<<<80, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(ring), static_cast<const B*>(backup), count, d_pos, d_accepted, d_error,
      path);
  return cudaGetLastError();
}

int flint_full_kv_commit_tree_nvfp4_device(void* full_kv, uint32_t visit_stride,
                                           uint32_t token_offset, const int32_t* d_pos, int count,
                                           const int32_t* d_accepted, const int32_t* d_error,
                                           const SpecAcceptPath* path, void* stream) {
  if (!full_kv || !d_pos || !d_accepted || !d_error || !path || count < 1 || count > 8)
    return cudaErrorInvalidValue;
  size_t blocks = (size_t(visit_stride) + 63) / 64;
  size_t data_bytes = blocks * 64 * 512;
  size_t scale_bytes = blocks * 64 * 64;
  size_t visit_bytes = 2 * (data_bytes + scale_bytes);
  FullNvfp4CommitTree<<<dim3(8, 2), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<uint8_t*>(full_kv), data_bytes, scale_bytes, visit_bytes, token_offset, d_pos,
      d_accepted, d_error, path);
  return cudaGetLastError();
}

int flint_full_kv_commit_tree_bf16_device(void* full_kv, uint32_t visit_stride,
                                          uint32_t token_offset, const int32_t* d_pos, int count,
                                          const int32_t* d_accepted, const int32_t* d_error,
                                          const SpecAcceptPath* path, void* stream) {
  if (!full_kv || !d_pos || !d_accepted || !d_error || !path || count < 1 || count > 8)
    return cudaErrorInvalidValue;
  FullBf16CommitTree<<<16, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<B*>(full_kv), visit_stride, token_offset, d_pos, d_accepted, d_error, path);
  return cudaGetLastError();
}

int flint_sconv_commit_tree_device(const float* trace, float* state, int planes, int channels,
                                   int count, const int32_t* d_accepted, const int32_t* d_error,
                                   const SpecAcceptPath* path, void* stream) {
  (void)d_accepted;
  if (!d_error || !path || count < 1 || count > 8 || planes < 1 || channels < 1)
    return cudaErrorInvalidValue;
  int width = channels % 4 == 0 ? channels / 4 : channels;
  dim3 grid((3 * width + 255) / 256, planes);
  auto s = static_cast<cudaStream_t>(stream);
  if (channels % 4 == 0)
    CommitTreeSconv<<<grid, 256, 0, s>>>(reinterpret_cast<const float4*>(trace),
                                         reinterpret_cast<float4*>(state), width, count, d_error,
                                         path);
  else
    CommitTreeSconv<<<grid, 256, 0, s>>>(trace, state, width, count, d_error, path);
  return cudaGetLastError();
}

int flint_sconv_commit_tree_host(const float* trace, float* state, int planes, int channels,
                                 int count, int accepted, const SpecAcceptPath* host_path,
                                 void* stream) {
  if (!host_path || count < 1 || count > 8 || accepted < 0 || accepted > count || planes < 1 ||
      channels < 1)
    return cudaErrorInvalidValue;
  auto row_for = [&](int offset_from_end) -> int {
    int step = accepted - offset_from_end;
    return step < 0 ? (3 + step) : (3 + int(host_path->nodes[step]));
  };
  int r0 = row_for(3), r1 = row_for(2), r2 = row_for(1);
  int width = channels % 4 == 0 ? channels / 4 : channels;
  dim3 grid((3 * width + 255) / 256, planes);
  auto s = static_cast<cudaStream_t>(stream);
  if (channels % 4 == 0)
    CommitTreeSconvHost<<<grid, 256, 0, s>>>(reinterpret_cast<const float4*>(trace),
                                             reinterpret_cast<float4*>(state), width, count, r0, r1,
                                             r2);
  else
    CommitTreeSconvHost<<<grid, 256, 0, s>>>(trace, state, width, count, r0, r1, r2);
  return cudaGetLastError();
}

int flint_taps_compact_tree_device(const void* taps_in, void* taps_out, int count,
                                   const int32_t* d_accepted, const int32_t* d_error,
                                   const SpecAcceptPath* path, void* stream) {
  if (!taps_in || !taps_out || !d_accepted || !d_error || !path || count < 1 || count > 8)
    return cudaErrorInvalidValue;
  CompactTapsTree<<<count, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4*>(taps_in), static_cast<uint4*>(taps_out), count, d_accepted, d_error,
      path);
  return cudaGetLastError();
}

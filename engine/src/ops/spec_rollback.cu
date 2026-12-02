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

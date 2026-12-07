#pragma once
#include <stdint.h>

#include "spec_tree.h"
#ifdef __cplusplus
extern "C" {
#endif
int flint_swa_kv_backup(void* ring, void* backup, int pos, int count, void* stream);
int flint_swa_kv_backup_device(void* ring, void* backup, const int32_t* d_pos, int count,
                               void* stream);
int flint_swa_kv_restore(void* ring, void* backup, int pos, int count, int accepted, void* stream);
int flint_swa_kv_restore_range(void* ring, void* backup, int pos, int count, int first, int end,
                               void* stream);
int flint_swa_kv_restore_device(void* ring, void* backup, const int32_t* d_pos, int count,
                                const int32_t* d_accepted_draft, const int32_t* d_error_code,
                                void* stream);
int flint_sconv_commit_trace_device(const float* trace, float* state, int planes, int channels,
                                    int count, const int32_t* d_accepted_draft,
                                    const int32_t* d_error_code, void* stream);
int flint_sconv_commit_trace(const float* trace, float* state, int planes, int channels, int count,
                             int accepted, void* stream);
int flint_swa_kv_commit_tree_device(void* ring, void* backup, const int32_t* d_pos, int count,
                                    const int32_t* d_accepted_draft, const int32_t* d_error_code,
                                    const SpecAcceptPath* path, void* stream);
int flint_full_kv_commit_tree_nvfp4_device(void* full_kv, uint32_t visit_stride,
                                           uint32_t token_offset, const int32_t* d_pos, int count,
                                           const int32_t* d_accepted_draft,
                                           const int32_t* d_error_code, const SpecAcceptPath* path,
                                           void* stream);
int flint_full_kv_commit_tree_bf16_device(void* full_kv, uint32_t visit_stride,
                                          uint32_t token_offset, const int32_t* d_pos, int count,
                                          const int32_t* d_accepted_draft,
                                          const int32_t* d_error_code, const SpecAcceptPath* path,
                                          void* stream);
int flint_sconv_commit_tree_device(const float* trace, float* state, int planes, int channels,
                                   int count, const int32_t* d_accepted_draft,
                                   const int32_t* d_error_code, const SpecAcceptPath* path,
                                   void* stream);
int flint_sconv_commit_tree_host(const float* trace, float* state, int planes, int channels,
                                 int count, int accepted, const SpecAcceptPath* host_path,
                                 void* stream);
int flint_taps_compact_tree_device(const void* taps_in, void* taps_out, int count,
                                   const int32_t* d_accepted_draft, const int32_t* d_error_code,
                                   const SpecAcceptPath* path, void* stream);
#ifdef __cplusplus
}
#endif

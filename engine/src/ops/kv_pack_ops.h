#pragma once
#include <stdint.h>

typedef struct KvStateArenaView KvStateArenaView;
#ifdef __cplusplus
extern "C" {
#endif
int flint_kv_pack_full_blocks(const KvStateArenaView* kv, uint32_t first_block, uint32_t num_blocks,
                              void* dst_packed, void* stream);
int flint_kv_unpack_full_blocks(const KvStateArenaView* kv, uint32_t first_block,
                                uint32_t num_blocks, const void* src_packed, void* stream);
#ifdef __cplusplus
}
#endif

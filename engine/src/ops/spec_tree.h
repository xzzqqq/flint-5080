#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct alignas(16) SpecTreeMeta {
  int8_t parent[8];
  int8_t depth[8];
  uint8_t mask[8];
  int8_t anc[8][3];
  uint8_t is_linear;
} SpecTreeMeta;

typedef struct alignas(16) SpecAcceptPath {
  int8_t nodes[8];
  int8_t final_anc[3];
  uint8_t is_linear;
} SpecAcceptPath;

#ifdef __cplusplus
}
#endif

#pragma once
#include <stdint.h>

#ifdef __cplusplus
#define FLINT_ALIGN16 alignas(16)
extern "C" {
#else
#define FLINT_ALIGN16 _Alignas(16)
#endif

typedef struct SpecTreeMeta {
  FLINT_ALIGN16 int8_t parent[8];
  int8_t depth[8];
  uint8_t mask[8];
  int8_t anc[8][3];
  uint8_t is_linear;
} SpecTreeMeta;

typedef struct SpecAcceptPath {
  FLINT_ALIGN16 int8_t nodes[8];
  int8_t final_anc[3];
  uint8_t is_linear;
} SpecAcceptPath;

#ifdef __cplusplus
}
#endif

#undef FLINT_ALIGN16

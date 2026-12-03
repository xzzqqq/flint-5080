#pragma once
#include <stdint.h>

typedef struct Fp8MatrixView {
  const uint8_t* data;  // [n, k], row-major E4M3FN
  const float* scale;   // [n, k / block_k], row-major
  uint32_t k, n;
  uint16_t block_k;
} Fp8MatrixView;

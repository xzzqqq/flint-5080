#pragma once
#include "fp8_matrix.h"

int flint_unembed_fp8(const void* hidden_bf16, Fp8MatrixView weight, void* logits_bf16, int rows,
                      int vocab, void* stream);

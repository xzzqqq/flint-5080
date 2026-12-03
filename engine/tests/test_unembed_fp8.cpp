#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.h"
#include "loader/arenas.h"
#include "ops/unembed_fp8_ops.h"

namespace {
using namespace flint;
constexpr int K = 2304, Padded = 201024, Vocab = 200058;
uint16_t Bf16(float x) {
  auto bits = std::bit_cast<uint32_t>(x);
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
template <class T>
DeviceBuffer Upload(const std::vector<T>& values) {
  size_t bytes = values.size() * sizeof(T);
  auto buffer = AllocateDeviceBuffer(bytes);
  CheckCuda(cudaMemcpy(buffer.get(), values.data(), bytes, cudaMemcpyHostToDevice));
  return buffer;
}
void Test(uint16_t block) {
  // Two occupied blocks per vocabulary row. The scales have more significand
  // bits than BF16. Their products with the E4M3 weights and power-of-two
  // inputs are exact in FP32, so the rounded reference has no tolerance.
  struct Term {
    int col;
    float weight;
  };
  std::vector<std::array<Term, 2>> terms(Vocab);
  std::vector<uint8_t> codes(size_t(Padded) * K);
  std::vector<float> scales(Padded * (K / block), 1.f);
  // Fill the last partial tile densely to exercise every K block. Its signed
  // unit weights and dyadic scales keep these FP32 sums exact in any order.
  constexpr int tail = Vocab / 16 * 16;
  for (int n = tail; n < Vocab; ++n) {
    for (int k = 0; k < K; ++k) {
      codes[size_t(n) * K + k] = ((k * 17 + n) % 7 < 3) ? 0xb8 : 0x38;
      scales[n * (K / block) + k / block] = (257 + (n + k / block) % 61) / 8192.f;
    }
  }
  for (int n = 0; n < tail; ++n) {
    for (int j = 0; j < 2; ++j) {
      int col = (37 * n + 17 + j * K / 2) % K;
      unsigned mag = 1 + (n + 13 * j) % 126;
      // Power-of-two E4M3 codes also let us exercise all 23 FP32 scale
      // mantissa bits without introducing any rounding in dequantization.
      bool full_scale = n % 3 == 0;
      if (full_scale) mag = 8 * (1 + (n + j) % 15);
      bool neg = (n + j) % 2;
      float value = std::ldexp(float(mag % 8 + (mag >= 8 ? 8 : 0)), std::max(int(mag / 8), 1) - 10);
      float scale = (1025 + (n * 7 + 23 * j) % 1024) / 8192.f;
      if (full_scale)
        scale = std::bit_cast<float>(0x3d000000u | ((n * 2654435761u + j) & 0x7fffffu));
      codes[size_t(n) * K + col] = mag | (neg ? 128 : 0);
      scales[n * (K / block) + col / block] = scale;
      terms[n][j] = {col, (neg ? -value : value) * scale};
    }
  }
  auto data = Upload(codes), scale = Upload(scales);
  Fp8MatrixView w{static_cast<const uint8_t*>(data.get()), static_cast<const float*>(scale.get()),
                  K, Padded, block};
  std::vector<uint16_t> hidden(32 * K);
  for (int t = 0; t < 32; ++t)
    for (int k = 0; k < K; ++k) {
      unsigned bits = (k + 1) * 2654435761u;
      hidden[t * K + k] =
          Bf16(std::ldexp((bits >> 31) ? -1.f : 1.f, int((bits >> 15) % 3) + (t * 7) % 25 - 6));
    }
  auto input = Upload(hidden);
  auto output = AllocateDeviceBuffer((32 * Vocab + 16) * sizeof(uint16_t));
  for (int rows : {1, 7, 8, 17, 32}) {
    size_t count = size_t(rows) * Vocab;
    std::vector<uint16_t> result(count + 16);
    CheckCuda(cudaMemset(output.get(), 0xab, result.size() * sizeof(uint16_t)));
    CheckCuda(flint_unembed_fp8(input.get(), w, output.get(), rows, Vocab, nullptr));
    CheckCuda(cudaMemcpy(result.data(), output.get(), result.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost));
    for (int t = 0; t < rows; ++t)
      for (int n = 0; n < Vocab; ++n) {
        float dot = 0;
        auto activation = [&](int col) {
          return std::bit_cast<float>(uint32_t(hidden[t * K + col]) << 16);
        };
        if (n < tail) {
          for (auto term : terms[n]) dot += term.weight * activation(term.col);
        } else {
          for (int k = 0; k < K; ++k) {
            float weight = (codes[size_t(n) * K + k] == 0xb8 ? -1.f : 1.f) *
                           scales[n * (K / block) + k / block];
            dot += weight * activation(k);
          }
        }
        if (result[t * Vocab + n] != Bf16(dot))
          throw std::runtime_error("unembed mismatch at row " + std::to_string(t) + ", column " +
                                   std::to_string(n));
      }
    for (size_t i = count; i < result.size(); ++i)
      if (result[i] != 0xabab) throw std::runtime_error("unembed wrote past vocabulary tail");
  }
}
}  // namespace
int main() {
  try {
    Test(64);
    Test(128);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#pragma once
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "loader/model_views.h"

namespace flint {
struct DaemonConfig {
  std::filesystem::path socket, baseline, state_dir, model_dir, draft_dir, golden_dir;
  FlintKvFormat full_kv_format = FLINT_KV_NVFP4;
  const char* FullKvFormatName() const {
    return full_kv_format == FLINT_KV_NVFP4 ? "nvfp4" : "bf16";
  }
  bool reset_baseline = false;
  unsigned kv_seq_len{}, scratch_mb{};
};
inline FlintKvFormat ParseFullKvFormat(std::string_view format) {
  if (format == "bf16") return FLINT_KV_BF16;
  if (format == "nvfp4") return FLINT_KV_NVFP4;
  throw std::invalid_argument("unknown full KV format: " + std::string(format));
}
int RunDaemon(std::span<char*> args);
}  // namespace flint

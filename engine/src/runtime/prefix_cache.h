#pragma once

#include <span>
#include <vector>

#include "loader/arenas.h"
#include "loader/kv_layout.h"

namespace flint {
struct HostPrefixCacheConfig {
  size_t host_bytes = 0;  // Pinned budget across both slabs. Zero disables host caching.
  uint32_t min_tokens = 512;
  uint32_t num_vram_slots = 1;  // Independently writable arena windows.
};

struct BlockKey {
  uint64_t hi, lo;
  uint32_t token_count;
  bool operator==(const BlockKey&) const = default;
};

struct PrefixPlan {
  uint32_t matched_tokens = 0;
  uint32_t pin_pos = 0;
  int restore_slot = -1;
  int logits_slot = -1;
  bool reset_kv = true;
  bool use_cached_logits = false;
  int host_entry = -1;
  bool restore_full_kv = false, host_exact_logits = false;
};

struct PrefixCacheStats {
  uint64_t hits = 0, misses = 0, saved_tokens = 0;
  uint32_t used_slots = 0;
  size_t host_cache_bytes = 0, host_cache_used_bytes = 0;
  uint32_t host_fixed_slots = 0, host_used_fixed_slots = 0;
  uint32_t host_blocks_total = 0, host_blocks_used = 0;
  uint64_t host_hits = 0, host_fixed_only_restores = 0, host_full_restores = 0;
  uint64_t host_spills = 0, host_saved_tokens = 0;
};

// Single worker owns the arena, snapshot metadata, and transfer stream.
class PrefixCache {
 public:
  PrefixCache(uint32_t slots, size_t vocab_size);  // Policy only.
  PrefixCache(uint32_t slots, const ModelConfig& config, uint32_t max_context,
              bool with_draft = false);
  explicit PrefixCache(HostPrefixCacheConfig host_cfg);
  PrefixCache(uint32_t slots, size_t vocab_size, HostPrefixCacheConfig host_cfg,
              FlintKvFormat format = FLINT_KV_BF16);
  // vram_slots counts L1 fixed snapshots for window 0.
  PrefixCache(uint32_t vram_slots, const ModelConfig& config, uint32_t max_context, bool with_draft,
              FlintKvFormat full_kv_format, HostPrefixCacheConfig host_cfg);
  bool has_snapshots() const { return !slots_.empty(); }
  PrefixCacheStats stats() const { return stats_; }
  PrefixPlan Match(std::span<const int32_t> prompt, uint32_t vram_slot = 0);
  std::span<const float> SlotLogits(int slot) const { return slots_.at(slot).last_logits; }
  void Restore(int slot, const KvStateArenaView& kv, cudaStream_t stream);
  void Save(std::span<const int32_t> tokens, const KvStateArenaView& kv,
            std::span<const float> last_logits, cudaStream_t stream);
  bool ShouldSaveHost(size_t token_count) const {
    return !host_entries_.empty() && token_count >= host_min_tokens_;
  }
  std::span<const float> HostEntryLogits(int entry_idx) const;
  void SaveHost(std::span<const int32_t> tokens, const KvStateArenaView& kv, uint32_t vram_slot,
                std::span<const float> last_logits, cudaStream_t stream);
  // Use the same ordered stream for the checkpoint, scratch and arena. Spill
  // before overwriting (or moving) a window, then advance OnKvWrite.
  void SpillBeforeKvWrite(uint32_t vram_slot, uint32_t write_pos, const KvStateArenaView& kv,
                          ScratchArenaView staging, cudaStream_t stream);
  void RestoreHost(int entry_idx, const KvStateArenaView& kv, uint32_t vram_slot,
                   bool restore_full_kv, ScratchArenaView staging, cudaStream_t stream);
  void OnKvWrite(uint32_t write_pos, uint32_t vram_slot = 0);
  void AppendLive(std::span<const int32_t> tokens, uint32_t vram_slot = 0);
  void DiscardLive(uint32_t vram_slot = 0) { live_tokens_.at(vram_slot).clear(); }
  void InvalidateSlot(uint32_t vram_slot);
  void InvalidateAll();

 private:
  struct Slot {
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;
    uint64_t lru_tick = 0;
    bool valid = false, has_logits = false;
  };
  struct HostEntry : Slot {
    int resident_vram_slot = -1;
    bool full_kv_spilled = false;
    KvStateArenaView source{};
    std::vector<int> blocks;
  };
  struct Block {
    BlockKey key{};
    unsigned refs = 0;
    int next = -1;
  };
  struct HostFree {
    void operator()(std::byte* ptr) const noexcept { cudaFreeHost(ptr); }
  };
  using HostBuffer = std::unique_ptr<std::byte, HostFree>;
  void InitHost(HostPrefixCacheConfig cfg, size_t vocab_size, uint32_t max_context, bool gpu);
  void DropHost(int index);
  int AcquireBlock(BlockKey key, int owner, uint32_t protected_mask);
  bool Spill(int index, const KvStateArenaView& kv, ScratchArenaView staging, cudaStream_t stream,
             uint32_t protected_mask);
  void SpillResidents(uint32_t vram_slot, uint32_t pos, const KvStateArenaView& kv,
                      ScratchArenaView staging, cudaStream_t stream, int protected_entry);
  KvStateArenaView CheckpointView(const KvStateArenaView& kv, size_t tokens) const;
  size_t BatchSize(ScratchArenaView staging) const;
  std::vector<HostEntry> host_entries_;
  std::vector<Block> blocks_;
  std::vector<int> buckets_, free_blocks_;
  HostBuffer fixed_host_, block_host_;
  uint32_t host_min_tokens_ = 0, host_max_context_ = 0;
  size_t block_bytes_ = 0;
  std::vector<Slot> slots_;
  std::vector<std::vector<int32_t>> live_tokens_;
  std::vector<int32_t> last_prompt_;
  uint64_t tick_ = 0;
  PrefixCacheStats stats_;
  KvArenaSizes sizes_{};
  DeviceBuffer snapshots_;
};
}  // namespace flint

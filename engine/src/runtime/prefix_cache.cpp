#include "runtime/prefix_cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <numeric>

#include "ops/kv_pack_ops.h"

namespace flint {
namespace {
constexpr uint32_t kMinPinGap = 16;
size_t CommonPrefix(std::span<const int32_t> a, std::span<const int32_t> b) {
  return std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
}
constexpr unsigned kMaxFixedSlots = 16;
size_t BlockCount(size_t tokens) { return (tokens + kHostKvBlockTokens - 1) / kHostKvBlockTokens; }
BlockKey ExtendKey(BlockKey key, std::span<const int32_t> tokens) {
  for (uint32_t token : tokens) {
    key.lo = (key.lo ^ token) * 0x9e3779b185ebca87ULL;
    key.hi = std::rotl(key.hi ^ key.lo, 27) * 0xc2b2ae3d27d4eb4fULL;
  }
  key.token_count += tokens.size();
  return key;
}
}  // namespace

PrefixCache::PrefixCache(uint32_t slots, size_t vocab_size) : slots_(slots), live_tokens_(1) {
  for (auto& slot : slots_) slot.last_logits.resize(vocab_size);
}
PrefixCache::PrefixCache(HostPrefixCacheConfig cfg)
    : PrefixCache(0, model::kUnpaddedVocabSize, cfg) {}
PrefixCache::PrefixCache(uint32_t slots, size_t vocab_size, HostPrefixCacheConfig cfg,
                         FlintKvFormat fmt)
    : PrefixCache(slots, vocab_size) {
  sizes_ = ComputeKvArenaSizes(model::MakeDefaultInklingConfig(), false, fmt);
  InitHost(cfg, vocab_size, 0, false);
}
PrefixCache::PrefixCache(uint32_t slots, const ModelConfig& config, uint32_t max_context,
                         bool with_draft)
    : PrefixCache(slots, config, max_context, with_draft, FLINT_KV_BF16, {}) {}
PrefixCache::PrefixCache(uint32_t slots, const ModelConfig& config, uint32_t max_context,
                         bool with_draft, FlintKvFormat fmt, HostPrefixCacheConfig cfg)
    : PrefixCache(slots, config.unpadded_vocab_size) {
  // The original live-only cache does not require model geometry.
  if (slots || cfg.host_bytes) sizes_ = ComputeKvArenaSizes(config, with_draft, fmt);
  InitHost(cfg, config.unpadded_vocab_size, max_context, true);
  for (auto& live : live_tokens_) live.reserve(max_context);
  if (slots || !host_entries_.empty()) last_prompt_.reserve(max_context);
  if (!slots) return;
  for (auto& slot : slots_) slot.tokens.reserve(max_context);
  if (slots > std::numeric_limits<size_t>::max() / sizes_.Fixed())
    throw std::length_error("prefix cache size overflow");
  snapshots_ = AllocateDeviceBuffer(slots * sizes_.Fixed());
}

void PrefixCache::InitHost(HostPrefixCacheConfig cfg, size_t vocab_size, uint32_t max_context,
                           bool gpu) {
  if (cfg.num_vram_slots != 1 && cfg.num_vram_slots != 2)
    throw std::invalid_argument("invalid number of active KV slots");
  live_tokens_.resize(cfg.num_vram_slots);
  if (!cfg.host_bytes) return;
  if (cfg.host_bytes < sizes_.Fixed())
    throw std::invalid_argument("host budget below one fixed slot");
  host_min_tokens_ = cfg.min_tokens;
  host_max_context_ = max_context;
  block_bytes_ = HostKvBlockBytes(sizes_.full_kv_format);
  size_t fixed = std::clamp<size_t>(cfg.host_bytes / 3 / sizes_.Fixed(), 1, kMaxFixedSlots);
  size_t count = (cfg.host_bytes - fixed * sizes_.Fixed()) / block_bytes_;
  if (count > INT32_MAX) throw std::length_error("too many host KV blocks");
  host_entries_.resize(fixed);
  for (auto& entry : host_entries_) {
    entry.tokens.reserve(max_context);
    entry.last_logits.resize(vocab_size);
    entry.blocks.reserve(std::min(count, gpu ? BlockCount(max_context) : count));
  }
  blocks_.resize(count);
  buckets_.resize(count, -1);
  free_blocks_.resize(count);
  std::iota(free_blocks_.rbegin(), free_blocks_.rend(), 0);
  if (gpu) {
    auto alloc = [](size_t bytes) {
      void* ptr = nullptr;
      CheckCuda(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault), "allocate pinned prefix cache");
      return HostBuffer(static_cast<std::byte*>(ptr));
    };
    fixed_host_ = alloc(fixed * sizes_.Fixed());
    if (count) block_host_ = alloc(count * block_bytes_);
  }
  stats_.host_cache_bytes = fixed * sizes_.Fixed() + count * block_bytes_;
  stats_.host_fixed_slots = fixed;
  stats_.host_blocks_total = count;
}

PrefixPlan PrefixCache::Match(std::span<const int32_t> prompt, uint32_t vram_slot) {
  PrefixPlan plan;
  const auto& live = live_tokens_.at(vram_slot);
  size_t live_lcp = CommonPrefix(prompt, live);
  if (live_lcp == live.size() && live_lcp < prompt.size()) plan.matched_tokens = live_lcp;
  if ((!vram_slot && has_snapshots()) || !host_entries_.empty()) {
    size_t best_lcp = std::max(live_lcp, CommonPrefix(prompt, last_prompt_));
    auto eligible = [&](const Slot& slot) {
      size_t n = CommonPrefix(prompt, slot.tokens);
      best_lcp = std::max(best_lcp, n);
      return n && n == slot.tokens.size() && (n < prompt.size() || slot.has_logits);
    };
    if (!vram_slot) {
      for (size_t i = 0; i < slots_.size(); ++i) {
        const auto& slot = slots_[i];
        if (!slot.valid || !eligible(slot) || slot.tokens.size() <= plan.matched_tokens) continue;
        plan.matched_tokens = slot.tokens.size();
        plan.use_cached_logits = plan.matched_tokens == prompt.size();
        plan.restore_slot =
            plan.use_cached_logits && live_lcp == live.size() && live_lcp == prompt.size() ? -1
                                                                                           : int(i);
        plan.logits_slot = plan.use_cached_logits ? int(i) : -1;
      }
    }
    for (size_t i = 0; i < host_entries_.size(); ++i) {
      const auto& e = host_entries_[i];
      if (!e.valid || !eligible(e)) continue;
      bool full = e.resident_vram_slot != int(vram_slot);
      if (full && BlockCount(e.tokens.size()) > blocks_.size()) continue;
      if (e.tokens.size() < plan.matched_tokens ||
          (e.tokens.size() == plan.matched_tokens && (!plan.restore_full_kv || full)))
        continue;
      plan.matched_tokens = e.tokens.size();
      plan.restore_slot = plan.logits_slot = -1;
      plan.host_entry = i;
      plan.restore_full_kv = full;
      plan.host_exact_logits = plan.use_cached_logits = plan.matched_tokens == prompt.size();
    }
    if (plan.logits_slot >= 0) slots_[plan.logits_slot].lru_tick = ++tick_;
    if (!prompt.empty()) best_lcp = std::min(best_lcp, prompt.size() - 1);
    if (!plan.use_cached_logits && best_lcp > plan.matched_tokens &&
        best_lcp - plan.matched_tokens >= kMinPinGap)
      plan.pin_pos = best_lcp;
    last_prompt_.assign(prompt.begin(), prompt.end());
  }
  plan.reset_kv = plan.matched_tokens == 0;
  if (plan.reset_kv)
    ++stats_.misses;
  else
    ++stats_.hits;
  stats_.saved_tokens += plan.matched_tokens;
  return plan;
}

void PrefixCache::Restore(int index, const KvStateArenaView& kv, cudaStream_t stream) {
  if (!has_snapshots()) return;
  auto& slot = slots_.at(index);
  if (!slot.valid) throw std::logic_error("invalid prefix snapshot");
  if (snapshots_) {
    auto* src = static_cast<const std::byte*>(snapshots_.get()) + index * sizes_.Fixed();
    CopySnapshotToFixedKv(kv, src, sizes_, stream);
  }
  live_tokens_[0] = slot.tokens;
  slot.lru_tick = ++tick_;
}

void PrefixCache::Save(std::span<const int32_t> tokens, const KvStateArenaView& kv,
                       std::span<const float> last_logits, cudaStream_t stream) {
  if (!has_snapshots()) return;
  auto it = std::find_if(slots_.begin(), slots_.end(), [&](const Slot& s) {
    return s.valid && std::ranges::equal(s.tokens, tokens);
  });
  if (it == slots_.end())
    it = std::min_element(slots_.begin(), slots_.end(), [](const Slot& a, const Slot& b) {
      return a.valid != b.valid ? !a.valid : a.lru_tick < b.lru_tick;
    });
  if (!last_logits.empty() && it->last_logits.size() != last_logits.size())
    throw std::invalid_argument("invalid prefix logits size");
  if (snapshots_) {
    auto* dst = static_cast<std::byte*>(snapshots_.get()) + (it - slots_.begin()) * sizes_.Fixed();
    CopyFixedKvToSnapshot(dst, kv, sizes_, stream);
  }
  it->tokens.assign(tokens.begin(), tokens.end());
  it->has_logits = !last_logits.empty();
  std::ranges::copy(last_logits, it->last_logits.begin());
  it->lru_tick = ++tick_;
  if (!it->valid) ++stats_.used_slots;
  it->valid = true;
}

std::span<const float> PrefixCache::HostEntryLogits(int index) const {
  const auto& e = host_entries_.at(index);
  return e.valid && e.has_logits ? std::span<const float>(e.last_logits) : std::span<const float>{};
}

KvStateArenaView PrefixCache::CheckpointView(const KvStateArenaView& kv, size_t tokens) const {
  if (fixed_host_ && (tokens > host_max_context_ || kv.full_kv_format != sizes_.full_kv_format ||
                      tokens > kv.max_full_seq_len || (sizes_.draft_swa && !kv.draft_swa_kv)))
    throw std::invalid_argument("incompatible host checkpoint KV view");
  auto view = kv;
  view.full_kv_visit_stride = FullKvStride(kv);
  view.max_full_seq_len = tokens;
  return view;
}

void PrefixCache::SaveHost(std::span<const int32_t> tokens, const KvStateArenaView& kv,
                           uint32_t vram_slot, std::span<const float> logits, cudaStream_t stream) {
  if (tokens.empty() || !ShouldSaveHost(tokens.size())) return;
  live_tokens_.at(vram_slot);
  auto source = CheckpointView(kv, tokens.size());
  auto it = std::find_if(host_entries_.begin(), host_entries_.end(), [&](const HostEntry& e) {
    return e.resident_vram_slot == int(vram_slot) && std::ranges::equal(e.tokens, tokens);
  });
  if (it == host_entries_.end())
    it = std::min_element(host_entries_.begin(), host_entries_.end(),
                          [](const auto& a, const auto& b) {
                            return a.valid != b.valid ? !a.valid : a.lru_tick < b.lru_tick;
                          });
  if (!logits.empty() && logits.size() != it->last_logits.size())
    throw std::invalid_argument("invalid host logits size");
  int index = it - host_entries_.begin();
  DropHost(index);
  if (fixed_host_)
    CopyFixedKvToHost(fixed_host_.get() + index * sizes_.Fixed(), kv, sizes_, stream);
  it->tokens.assign(tokens.begin(), tokens.end());
  std::ranges::copy(logits, it->last_logits.begin());
  it->has_logits = !logits.empty();
  it->lru_tick = ++tick_;
  it->source = source;
  it->resident_vram_slot = vram_slot;
  it->valid = true;
  ++stats_.host_used_fixed_slots;
  stats_.host_cache_used_bytes += sizes_.Fixed();
}

void PrefixCache::DropHost(int index) {
  auto& e = host_entries_[index];
  if (!e.valid) return;
  for (int id : e.blocks) {
    auto& block = blocks_[id];
    if (--block.refs) continue;
    int* link = &buckets_[block.key.lo % buckets_.size()];
    while (*link != id) link = &blocks_[*link].next;
    *link = block.next;
    free_blocks_.push_back(id);
    --stats_.host_blocks_used;
    stats_.host_cache_used_bytes -= block_bytes_;
  }
  e.blocks.clear();
  e.resident_vram_slot = -1;
  e.valid = e.full_kv_spilled = false;
  --stats_.host_used_fixed_slots;
  stats_.host_cache_used_bytes -= sizes_.Fixed();
}

int PrefixCache::AcquireBlock(BlockKey key, int owner, uint32_t protected_mask) {
  auto& head = buckets_[key.lo % buckets_.size()];
  for (int id = head; id != -1; id = blocks_[id].next)
    if (blocks_[id].key == key) {
      ++blocks_[id].refs;
      return id;
    }
  while (free_blocks_.empty()) {
    int victim = -1;
    for (int i = 0; i < int(host_entries_.size()); ++i) {
      const auto& e = host_entries_[i];
      if (i == owner || (protected_mask & (1u << i)) || e.blocks.empty()) continue;
      if (victim < 0 || e.lru_tick < host_entries_[victim].lru_tick) victim = i;
    }
    if (victim < 0) return -1;
    DropHost(victim);
  }
  int id = free_blocks_.back();
  free_blocks_.pop_back();
  blocks_[id] = {key, 1, head};
  head = id;
  ++stats_.host_blocks_used;
  stats_.host_cache_used_bytes += block_bytes_;
  return id;
}

size_t PrefixCache::BatchSize(ScratchArenaView staging) const {
  if (!fixed_host_) return blocks_.size();
  if (!staging.device_ptr || staging.bytes < block_bytes_ ||
      reinterpret_cast<uintptr_t>(staging.device_ptr) % 16)
    throw std::invalid_argument("KV staging needs one aligned host block");
  return staging.bytes / block_bytes_;
}

bool PrefixCache::Spill(int index, const KvStateArenaView& kv, ScratchArenaView staging,
                        cudaStream_t stream, uint32_t protected_mask) {
  auto& e = host_entries_[index];
  if (e.full_kv_spilled) return true;
  size_t count = BlockCount(e.tokens.size());
  if (count > blocks_.size()) {
    DropHost(index);
    return false;
  }
  auto view = CheckpointView(kv, e.tokens.size());
  size_t batch = BatchSize(staging), first = 0, pending = 0;
  auto flush = [&] {
    if (pending && fixed_host_) {
      CheckCuda(flint_kv_pack_full_blocks(&view, first, pending, staging.device_ptr, stream),
                "pack prefix KV");
      for (size_t j = 0; j < pending; ++j)
        CheckCuda(cudaMemcpyAsync(block_host_.get() + e.blocks[first + j] * block_bytes_,
                                  static_cast<std::byte*>(staging.device_ptr) + j * block_bytes_,
                                  block_bytes_, cudaMemcpyDeviceToHost, stream),
                  "spill prefix KV");
    }
    pending = 0;
  };
  BlockKey key{0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0};
  auto remaining = std::span(e.tokens);
  try {
    for (size_t b = 0; b < count; ++b) {
      auto tokens = remaining.first(std::min<size_t>(remaining.size(), kHostKvBlockTokens));
      key = ExtendKey(key, tokens);
      remaining = remaining.subspan(tokens.size());
      int id = AcquireBlock(key, index, protected_mask);
      if (id < 0) {
        DropHost(index);
        return false;
      }
      e.blocks.push_back(id);
      if (blocks_[id].refs == 1) {
        if (!pending) first = b;
        if (++pending == batch) flush();
      } else {
        flush();
      }
    }
    flush();
  } catch (...) {
    DropHost(index);
    throw;
  }
  e.full_kv_spilled = true;
  ++stats_.host_spills;
  return true;
}

void PrefixCache::SpillResidents(uint32_t vram_slot, uint32_t pos, const KvStateArenaView& kv,
                                 ScratchArenaView staging, cudaStream_t stream,
                                 int protected_entry) {
  std::array<int, kMaxFixedSlots> order;
  size_t n = 0;
  for (int i = 0; i < int(host_entries_.size()); ++i) {
    const auto& e = host_entries_[i];
    if (e.resident_vram_slot == int(vram_slot) && e.tokens.size() > pos) order[n++] = i;
  }
  std::sort(order.begin(), order.begin() + n,
            [&](int a, int b) { return host_entries_[a].lru_tick > host_entries_[b].lru_tick; });
  uint32_t mask = protected_entry < 0 ? 0 : 1u << protected_entry;
  for (size_t j = 0; j < n; ++j) {
    int i = order[j];
    auto& e = host_entries_[i];
    if (e.valid && Spill(i, kv, staging, stream, mask)) {
      e.resident_vram_slot = -1;
      mask |= 1u << i;
    }
  }
}

void PrefixCache::SpillBeforeKvWrite(uint32_t vram_slot, uint32_t write_pos,
                                     const KvStateArenaView& kv, ScratchArenaView staging,
                                     cudaStream_t stream) {
  live_tokens_.at(vram_slot);
  if (!host_entries_.empty()) SpillResidents(vram_slot, write_pos, kv, staging, stream, -1);
}

void PrefixCache::RestoreHost(int index, const KvStateArenaView& kv, uint32_t vram_slot, bool full,
                              ScratchArenaView staging, cudaStream_t stream) {
  auto& live = live_tokens_.at(vram_slot);
  auto& e = host_entries_.at(index);
  if (!e.valid || (!full && e.resident_vram_slot != int(vram_slot)))
    throw std::logic_error("unavailable host checkpoint");
  auto view = CheckpointView(kv, e.tokens.size());
  if (full) {
    // A cross-slot hit may precede the first write in the source slot.
    if (!Spill(index, e.source, staging, stream, 0))
      throw std::logic_error("host checkpoint too large");
    size_t batch = BatchSize(staging);
    SpillResidents(vram_slot, 0, kv, staging, stream, index);
    OnKvWrite(0, vram_slot);
    if (fixed_host_) {
      for (size_t first = 0; first < e.blocks.size(); first += batch) {
        size_t n = std::min(batch, e.blocks.size() - first);
        for (size_t j = 0; j < n; ++j)
          CheckCuda(cudaMemcpyAsync(static_cast<std::byte*>(staging.device_ptr) + j * block_bytes_,
                                    block_host_.get() + e.blocks[first + j] * block_bytes_,
                                    block_bytes_, cudaMemcpyHostToDevice, stream),
                    "load prefix KV");
        CheckCuda(flint_kv_unpack_full_blocks(&view, first, n, staging.device_ptr, stream),
                  "unpack prefix KV");
      }
    }
  }
  live.clear();  // A failed fixed-state DMA must not leave a usable live match.
  if (fixed_host_)
    CopyHostToFixedKv(kv, fixed_host_.get() + index * sizes_.Fixed(), sizes_, stream);
  e.resident_vram_slot = vram_slot;
  e.source = view;
  live = e.tokens;
  e.lru_tick = ++tick_;
  ++stats_.host_hits;
  ++(full ? stats_.host_full_restores : stats_.host_fixed_only_restores);
  stats_.host_saved_tokens += live.size();
}

void PrefixCache::OnKvWrite(uint32_t write_pos, uint32_t vram_slot) {
  auto& live = live_tokens_.at(vram_slot);
  if (vram_slot == 0) {
    for (auto& s : slots_)
      if (s.valid && s.tokens.size() > write_pos) {
        s.valid = false;
        --stats_.used_slots;
      }
  }
  // Callers without scratch may skip spilling. Never offer overwritten KV.
  for (int i = 0; i < int(host_entries_.size()); ++i) {
    auto& e = host_entries_[i];
    if (e.resident_vram_slot == int(vram_slot) && e.tokens.size() > write_pos) {
      if (!e.full_kv_spilled) DropHost(i);
      e.resident_vram_slot = -1;
    }
  }
  if (live.size() > write_pos) live.resize(write_pos);
}
void PrefixCache::AppendLive(std::span<const int32_t> tokens, uint32_t vram_slot) {
  auto& live = live_tokens_.at(vram_slot);
  live.insert(live.end(), tokens.begin(), tokens.end());
}
void PrefixCache::InvalidateSlot(uint32_t vram_slot) {
  OnKvWrite(0, vram_slot);
  if (!vram_slot) {
    for (auto& s : slots_) s.valid = false;
    stats_.used_slots = 0;
  }
}
void PrefixCache::InvalidateAll() {
  for (uint32_t slot = 0; slot < live_tokens_.size(); ++slot) InvalidateSlot(slot);
  for (int i = 0; i < int(host_entries_.size()); ++i) DropHost(i);
  last_prompt_.clear();
}
}  // namespace flint

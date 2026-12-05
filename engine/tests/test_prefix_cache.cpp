#include <array>
#include <iostream>
#include <numeric>
#include <random>

#include "ops/kv_pack_ops.h"
#include "runtime/prefix_cache.h"

namespace {
using namespace flint;
using Tokens = std::vector<int32_t>;
void Require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
void Cold(PrefixPlan p) {
  Require(p.reset_kv && !p.matched_tokens && p.restore_slot == -1 && p.logits_slot == -1 &&
              !p.use_cached_logits,
          "expected cold plan");
}
void ZeroSnapshotsLiveContinuation() {
  PrefixCache c(0, model::MakeDefaultInklingConfig(), 64);
  Tokens prefix{1, 2}, prompt{1, 2, 3};
  Require(!c.has_snapshots(), "unexpected snapshot allocation");
  c.AppendLive(prefix);
  c.Save(prefix, {}, {}, nullptr);
  c.Restore(0, {}, nullptr);
  auto hit = c.Match(prompt);
  Require(hit.matched_tokens == 2 && !hit.reset_kv && hit.restore_slot == -1 && !hit.pin_pos &&
              c.stats().hits == 1 && c.stats().saved_tokens == 2,
          "strict extension should reuse live KV");
  Cold(c.Match(prefix));
  c.AppendLive(Tokens{3});
  Cold(c.Match(Tokens{1, 2, 9}));
  c.OnKvWrite(2);
  Require(c.Match(prompt).matched_tokens == 2, "truncate live KV");
  c.DiscardLive();
  Cold(c.Match(prompt));
  c.AppendLive(prefix);
  c.InvalidateAll();
  Cold(c.Match(prompt));
  Require(c.stats().misses == 4 && c.stats().used_slots == 0, "zero-snapshot counters");
}
void WatermarkAndLogits() {
  PrefixCache c(3, 2);
  Tokens p{1, 2}, extended{1, 2, 3}, tail{3}, longer{1, 2, 3, 4};
  std::vector<float> logits{2, 1};
  c.AppendLive(p);
  c.Save(p, {}, {}, nullptr);
  Cold(c.Match(p));  // Exact state alone cannot produce the next token.
  auto hit = c.Match(extended);
  Require(hit.matched_tokens == 2 && !hit.reset_kv && hit.restore_slot == -1, "live tie");
  c.Save(p, {}, logits, nullptr);
  auto exact = c.Match(p);
  Require(exact.use_cached_logits && exact.restore_slot == -1 && exact.logits_slot >= 0 &&
              std::ranges::equal(c.SlotLogits(exact.logits_slot), logits),
          "live exact");
  c.AppendLive(tail);
  c.Save(extended, {}, logits, nullptr);
  auto stripped = c.Match(Tokens{1, 2, 7});
  Require(stripped.matched_tokens == 2 && stripped.restore_slot >= 0, "stripped L2");
  exact = c.Match(p);
  Require(
      exact.use_cached_logits && exact.restore_slot == exact.logits_slot && exact.restore_slot >= 0,
      "exact restore");
  c.Restore(exact.restore_slot, {}, nullptr);
  Require(c.Match(p).restore_slot == -1 && c.stats().used_slots == 2, "restore without write");
  hit = c.Match(longer);
  Require(hit.restore_slot >= 0 && hit.matched_tokens == 3, "longer L2 beats live");
  c.OnKvWrite(2);
  hit = c.Match(longer);
  Require(c.stats().used_slots == 1 && hit.matched_tokens == 2 && hit.restore_slot == -1,
          "preserve equal watermark only");
  c.AppendLive(tail);
  c.OnKvWrite(1);
  Require(c.stats().used_slots == 0 && c.Match(extended).matched_tokens == 1, "truncate live");
  c.InvalidateAll();
  Cold(c.Match(extended));
}
void DraftSnapshot() {
  auto config = model::MakeDefaultInklingConfig();
  config.has_draft = 1;
  config.draft = model::kDraftConfig;
  const auto sizes = ComputeKvArenaSizes(config, true);
  Require(sizes.Fixed() == ComputeKvArenaSizes(config).Fixed() + 5 * 2056 * 4096,
          "Draft snapshot size");
  auto arena = KvStateArena::Allocate(config, 16, true);
  PrefixCache cache(1, config, 16, true);
  Tokens prompt{1, 2};
  std::vector<float> logits(config.unpadded_vocab_size);
  auto& kv = arena.view();
  CheckCuda(cudaMemset(kv.draft_swa_kv, 0x5a, sizes.draft_swa));
  cache.Save(prompt, kv, logits, nullptr);
  auto plan = cache.Match(prompt);
  Require(plan.use_cached_logits, "exact draft hit");
  CheckCuda(cudaMemset(kv.draft_swa_kv, 0, sizes.draft_swa));
  cache.Restore(plan.restore_slot, kv, nullptr);
  std::vector<unsigned char> restored(sizes.draft_swa);
  CheckCuda(cudaMemcpy(restored.data(), kv.draft_swa_kv, restored.size(), cudaMemcpyDeviceToHost));
  Require(std::ranges::all_of(restored, [](auto v) { return v == 0x5a; }), "restore Draft SWA");
  cache.OnKvWrite(1);
  Require(!cache.Match(prompt).use_cached_logits, "invalidated prefix");
}
void Pinning() {
  PrefixCache c(3, 0);
  Tokens shared(32);
  std::iota(shared.begin(), shared.end(), 0);
  Tokens a = shared, b = shared, d = shared;
  a.push_back(81);
  b.push_back(82);
  d.push_back(83);
  Cold(c.Match(a));
  c.AppendLive(a);
  c.Save(a, {}, {}, nullptr);
  auto plan = c.Match(b);
  Cold(plan);
  Require(plan.pin_pos == shared.size(), "pin divergent prefix");
  c.OnKvWrite(0);
  c.AppendLive(shared);
  c.Save(shared, {}, {}, nullptr);
  c.AppendLive(std::span(b).last(1));
  c.Save(b, {}, {}, nullptr);
  plan = c.Match(d);
  Require(plan.matched_tokens == shared.size() && plan.restore_slot >= 0 && !plan.pin_pos,
          "reuse adaptive checkpoint");
  Require(c.stats().hits == 1 && c.stats().misses == 2 && c.stats().saved_tokens == shared.size(),
          "match counters");
  c.InvalidateAll();
  Cold(c.Match(d));
  Require(c.stats().used_slots == 0 && c.Match(d).pin_pos == shared.size(), "last prompt alone");
  c.InvalidateAll();
  c.Match(std::span(a).first(16));
  Require(!c.Match(std::span(b).first(16)).pin_pos, "capped LCP below minimum gap");
}
void Eviction() {
  PrefixCache c(3, 1);
  Tokens path{1, 2, 3, 4};
  std::span<const int32_t> tokens(path);
  std::vector<float> logits{1};
  for (size_t pos = 0; pos < 3; ++pos) {
    c.OnKvWrite(pos);
    c.AppendLive(tokens.subspan(pos, 1));
    c.Save(tokens.first(pos + 1), {}, logits, nullptr);
  }
  auto a = tokens.first(1);
  c.Restore(c.Match(a).restore_slot, {}, nullptr);
  logits[0] = 2;
  c.Save(a, {}, logits, nullptr);
  c.Restore(c.Match(tokens).restore_slot, {}, nullptr);
  c.OnKvWrite(3);
  c.AppendLive(tokens.last(1));
  c.Save(tokens, {}, logits, nullptr);
  auto exact = c.Match(a);
  Require(exact.use_cached_logits && c.SlotLogits(exact.logits_slot)[0] == 2, "refreshed logits");
  Require(c.stats().used_slots == 3 && c.Match(tokens.first(2)).matched_tokens == 1 &&
              c.Match(tokens.first(3)).use_cached_logits,
          "evict least recently used");
}
constexpr auto kConfig = model::MakeDefaultInklingConfig();
static_assert(HostKvBlockBytes(FLINT_KV_BF16) == 8388608);
static_assert(HostKvBlockBytes(FLINT_KV_NVFP4) == 2359296);

void HostPolicy() {
  auto fixed = ComputeKvArenaSizes(kConfig).Fixed();
  PrefixCache c(1, 1, {6 * fixed, 256, 2});
  Tokens path(300);
  std::iota(path.begin(), path.end(), 0);
  auto prefix = std::span(path).first(256);
  std::array logits{1.f};
  Require(!c.ShouldSaveHost(255) && c.ShouldSaveHost(256), "host threshold");
  c.SaveHost(prefix, {}, 0, logits, nullptr);
  c.AppendLive(prefix);
  Require(c.Match(path).host_entry < 0, "live wins host tie");
  c.DiscardLive();
  int a = c.Match(path).host_entry;
  Require(a >= 0 && !c.Match(path).restore_full_kv, "cancel preserves resident checkpoint");
  c.Save(prefix, {}, logits, nullptr);
  Require(c.Match(path).restore_slot >= 0 && c.Match(path, 1).host_entry == a, "slot-local L1");
  c.SaveHost(path, {}, 0, {}, nullptr);
  Require(c.Match(path, 1).matched_tokens == 256, "exact without host logits falls back");
  auto extended = path;
  extended.push_back(300);
  int b = c.Match(extended).host_entry;
  Require(b >= 0 && b != a && c.HostEntryLogits(b).empty(), "longest host checkpoint");
  auto diverged = path;
  diverged.back()++;
  Require(c.Match(diverged, 1).pin_pos == 299, "adaptive pin from host");
  c.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  c.OnKvWrite(0);
  Require(c.stats().host_spills == 2 && c.stats().host_blocks_used == 2, "shared prefix block");
  c.RestoreHost(a, {}, 1, true, {}, nullptr);
  Require(c.Match(prefix, 1).host_exact_logits && !c.Match(prefix, 1).restore_full_kv &&
              c.HostEntryLogits(a)[0] == 1.f,
          "restored exact host logits");
  c.RestoreHost(a, {}, 1, false, {}, nullptr);
  c.SaveHost(diverged, {}, 0, {}, nullptr);  // Evict b, which references a's block.
  Require(c.stats().host_blocks_used == 1 && c.Match(extended).matched_tokens == 256 &&
              c.stats().host_used_fixed_slots == 2,
          "fixed LRU releases private tail");
  c.InvalidateSlot(1);
  Require(c.Match(prefix, 1).restore_full_kv && c.stats().host_saved_tokens == 512 &&
              c.stats().host_full_restores == 1 && c.stats().host_fixed_only_restores == 1,
          "slot invalidation");
  c.InvalidateAll();
  Require(!c.stats().host_cache_used_bytes && !c.stats().host_blocks_used &&
              !c.stats().host_used_fixed_slots,
          "host refcount cleanup");
}

void HostSlotTiesAndChainedHashes() {
  PrefixCache cache(0, 1, {6 * ComputeKvArenaSizes(kConfig).Fixed(), 1, 2});
  Tokens tokens(512, 7);
  std::array logits{1.f};
  cache.SaveHost(tokens, {}, 0, logits, nullptr);
  cache.SaveHost(tokens, {}, 1, logits, nullptr);
  auto a = cache.Match(tokens), b = cache.Match(tokens, 1);
  Require(a.host_entry != b.host_entry && !a.restore_full_kv && !b.restore_full_kv,
          "prefer an intact copy in the matching window");
  cache.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  cache.SpillBeforeKvWrite(1, 0, {}, {}, nullptr);
  Require(cache.stats().host_blocks_used == 2, "identical checkpoints share all host blocks");
  tokens[0]++;
  cache.SaveHost(tokens, {}, 0, logits, nullptr);
  cache.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  Require(cache.stats().host_blocks_used == 4, "equal suffix depends on earlier prefix tokens");
}

void BlockPressure() {
  auto fixed = ComputeKvArenaSizes(kConfig).Fixed();
  PrefixCache c(0, 1, {6 * fixed, 1, 2});
  size_t capacity = c.stats().host_blocks_total;
  Tokens path(capacity * kHostKvBlockTokens, 1);
  auto shorter = std::span(path).first(path.size() - 1);
  std::array logits{0.f};
  c.SaveHost(shorter, {}, 0, logits, nullptr);
  c.SaveHost(path, {}, 0, logits, nullptr);
  c.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  Require(c.stats().host_used_fixed_slots == 1 && c.stats().host_blocks_used == capacity &&
              c.Match(path).host_exact_logits && !c.Match(shorter).matched_tokens,
          "MRU spill priority");
  Tokens other{2};
  c.SaveHost(other, {}, 1, logits, nullptr);
  c.SpillBeforeKvWrite(1, 0, {}, {}, nullptr);
  Require(c.stats().host_blocks_used == 1 && !c.Match(path).matched_tokens &&
              c.Match(other).restore_full_kv,
          "block-pool LRU evicts older checkpoint");
  path.push_back(1);
  c.SaveHost(path, {}, 0, logits, nullptr);
  c.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  Require(!c.Match(path).matched_tokens && c.stats().host_blocks_used == 1, "oversized entry");
  PrefixCache small(0, 1, {fixed, 1, 2});
  small.SaveHost(other, {}, 0, logits, nullptr);
  Require(small.Match(other).host_exact_logits && !small.Match(other, 1).matched_tokens,
          "fixed-only pool");
  small.SpillBeforeKvWrite(0, 0, {}, {}, nullptr);
  Cold(small.Match(other));
}

// Enumerate logical rows independently of the CUDA tile indexing. Keep the
// full backing allocation in the comparison to catch writes outside a window.
void BlockRoundTrip(FlintKvFormat fmt) {
  constexpr unsigned capacity = 323, offset = 64, length = 259;
  const bool packed = fmt == FLINT_KV_NVFP4;
  const unsigned stride = packed ? 384 : capacity;
  auto full_bytes = ComputeKvArenaSizes(kConfig, false, fmt).FullBytes(capacity);
  auto block_bytes = HostKvBlockBytes(fmt);
  std::vector<uint8_t> input(full_bytes), expected_full(full_bytes, 0xcc),
      expected_packed(2 * block_bytes), readback(2 * block_bytes);
  std::mt19937 rng(17);
  for (auto& byte : input) byte = static_cast<uint8_t>(rng());
  size_t plane = 0;
  for (unsigned v = 0; v < model::kNumFullVisits; ++v) {
    size_t packed_plane = v * block_bytes / model::kNumFullVisits;
    for (unsigned p = 0; p < (packed ? 4u : 2u); ++p) {
      unsigned row = packed ? (p < 2 ? 64 : 8) : 256;
      auto index = [&](unsigned t, unsigned h) -> size_t {
        return packed ? ((t / 64 * 8 + h) * 64 + t % 64) * row : (t * 8 + h) * row;
      };
      for (unsigned t = 0; t < length; ++t) {
        for (unsigned h = 0; h < 8; ++h) {
          size_t src = plane + index(offset + t, h);
          size_t dst = (t / 256) * block_bytes + packed_plane + index(t % 256, h);
          std::copy_n(input.begin() + src, row, expected_packed.begin() + dst);
          std::copy_n(input.begin() + src, row, expected_full.begin() + src);
        }
      }
      plane += stride * 8 * row;
      packed_plane += 256 * 8 * row;
    }
  }
  auto full = AllocateDeviceBuffer(full_bytes);
  auto staging = AllocateDeviceBuffer(readback.size());
  KvStateArenaView kv{.max_full_seq_len = length,
                      .full_kv = full.get(),
                      .full_kv_format = uint8_t(fmt),
                      .full_kv_token_offset = offset,
                      .full_kv_visit_stride = capacity};
  CheckCuda(cudaMemcpy(full.get(), input.data(), input.size(), cudaMemcpyHostToDevice));
  CheckCuda(cudaMemset(staging.get(), 0xee, readback.size()));
  CheckCuda(flint_kv_pack_full_blocks(&kv, 0, 2, staging.get(), nullptr));
  CheckCuda(cudaMemcpy(readback.data(), staging.get(), readback.size(), cudaMemcpyDeviceToHost));
  Require(readback == expected_packed, "packed visit and tail layout");
  CheckCuda(cudaMemset(full.get(), 0xcc, full_bytes));
  CheckCuda(flint_kv_unpack_full_blocks(&kv, 0, 2, staging.get(), nullptr));
  CheckCuda(cudaMemcpy(input.data(), full.get(), input.size(), cudaMemcpyDeviceToHost));
  Require(input == expected_full, "unpack changed padding or adjacent window");
}

void HostTransfers(FlintKvFormat fmt) {
  constexpr uint32_t capacity = 640;
  const auto sizes = ComputeKvArenaSizes(kConfig, false, fmt);
  auto arena = KvStateArena::Allocate(kConfig, capacity, false, fmt, 2);
  auto src = arena.slot_view(0, 0, 319);
  auto dst = arena.slot_view(1, 320, 320);
  Require(arena.num_fixed_slots() == 2 && src.full_kv == dst.full_kv &&
              static_cast<std::byte*>(dst.swa_kv) - static_cast<std::byte*>(src.swa_kv) ==
                  ptrdiff_t(sizes.Fixed()) &&
              dst.full_kv_visit_stride == capacity && dst.full_kv_token_offset == 320 &&
              KvStateArena::MaxFullSeqLenForBudget(kConfig, arena.view().arena_bytes, false, fmt,
                                                   2) == capacity,
          "two-slot arena layout and budget");
  for (auto args :
       {std::array{2u, 0u, 1u}, std::array{0u, 1u, 1u}, std::array{1u, 64u, UINT32_MAX}}) {
    try {
      (void)arena.slot_view(args[0], args[1], args[2]);
    } catch (const std::out_of_range&) {
      continue;
    }
    throw std::runtime_error("invalid slot window accepted");
  }
  const auto block = HostKvBlockBytes(fmt);
  auto scratch = ScratchArena::Allocate(block);
  PrefixCache cache(0, kConfig, capacity, false, fmt, {sizes.Fixed() + 2 * block, 1, 2});
  Tokens prefix(259, 1), prompt(260, 1);
  CheckCuda(cudaMemset(src.full_kv, 0x81, sizes.FullBytes(capacity)));
  CheckCuda(cudaMemset(src.swa_kv, 0x25, sizes.Fixed()));
  cache.SaveHost(prefix, src, 0, {}, nullptr);
  cache.DiscardLive();
  auto plan = cache.Match(prompt);
  Require(!plan.restore_full_kv && !cache.stats().host_blocks_used, "lazy fixed-only save");
  CheckCuda(cudaMemset(src.swa_kv, 0, sizes.Fixed()));
  cache.RestoreHost(plan.host_entry, src, 0, false, {}, nullptr);
  auto check_fixed = [&](const KvStateArenaView& kv) {
    for (auto [ptr, bytes] : FixedKvRegions(kv, sizes)) {
      if (!bytes) continue;
      uint8_t val{};
      CheckCuda(
          cudaMemcpy(&val, static_cast<uint8_t*>(ptr) + bytes - 1, 1, cudaMemcpyDeviceToHost));
      Require(val == 0x25, "host fixed restore");
    }
  };
  check_fixed(src);
  cache.SpillBeforeKvWrite(0, 17, src, scratch.view(), nullptr);
  cache.OnKvWrite(17);
  CheckCuda(cudaMemset(src.full_kv, 0xee, sizes.FullBytes(capacity)));
  plan = cache.Match(prompt, 1);
  Require(plan.restore_full_kv && cache.stats().host_blocks_used == 2,
          "lazy spill before overwrite");
  cache.RestoreHost(plan.host_entry, dst, 1, true, scratch.view(), nullptr);
  check_fixed(dst);
  auto last = fmt == FLINT_KV_BF16
                  ? reinterpret_cast<uint8_t*>(
                        VisitKvCache(dst, {.is_full_attention = 1, .kv_slot_idx = 7}).v) +
                        258 * 2048
                  : VisitFullKvNvfp4(dst, 7).scale_v + ((4 * 8 + 7) * 64 + 2) * 8;
  std::array<uint8_t, 2> pair{};
  size_t step = fmt == FLINT_KV_BF16 ? 2048 : 8;
  CheckCuda(cudaMemcpy(&pair[0], last, 1, cudaMemcpyDeviceToHost));
  CheckCuda(cudaMemcpy(&pair[1], last + step, 1, cudaMemcpyDeviceToHost));
  Require(pair == std::array<uint8_t, 2>{0x81, 0xee}, "cross-slot partial tail restore");
}

void HostDedupTransfers() {
  auto sizes = ComputeKvArenaSizes(kConfig, false, FLINT_KV_NVFP4);
  auto arena = KvStateArena::Allocate(kConfig, 640, false, FLINT_KV_NVFP4, 2);
  auto a = arena.slot_view(0, 0, 320), b = arena.slot_view(1, 320, 320);
  auto scratch = ScratchArena::Allocate(2 * HostKvBlockBytes(FLINT_KV_NVFP4));
  PrefixCache cache(0, kConfig, 320, false, FLINT_KV_NVFP4, {6 * sizes.Fixed(), 1, 2});
  Tokens path(257, 1);
  std::vector<float> logits(kConfig.unpadded_vocab_size, 0.75f);
  auto prefix = std::span(path).first(256);
  CheckCuda(cudaMemset(a.full_kv, 0x32, sizes.FullBytes(640)));
  CheckCuda(cudaMemset(a.swa_kv, 0x73, sizes.Fixed()));
  cache.SaveHost(prefix, a, 0, logits, nullptr);
  CheckCuda(cudaMemset(a.swa_kv, 0x56, 1));
  cache.SaveHost(path, a, 0, {}, nullptr);
  // Cross-slot restore while both checkpoints are still resident in window 0.
  auto plan = cache.Match(prefix, 1);
  Require(plan.host_exact_logits && plan.restore_full_kv, "cross-slot resident match");
  cache.RestoreHost(plan.host_entry, b, 1, true, scratch.view(), nullptr);
  cache.SpillBeforeKvWrite(0, 0, a, scratch.view(), nullptr);
  Require(cache.stats().host_blocks_used == 2 && cache.stats().host_spills == 2,
          "lazy cross-slot spill shares full block");
  cache.OnKvWrite(0);
  CheckCuda(cudaMemset(a.full_kv, 0, sizes.FullBytes(640)));
  cache.InvalidateSlot(1);
  auto probe = path;
  probe.push_back(2);
  plan = cache.Match(probe);
  cache.RestoreHost(plan.host_entry, a, 0, true, scratch.view(), nullptr);
  auto plane = VisitFullKvNvfp4(a, 7);
  for (size_t pos : {0u, 256u * 512}) {
    uint8_t byte{};
    CheckCuda(cudaMemcpy(&byte, plane.v + pos, 1, cudaMemcpyDeviceToHost));
    Require(byte == 0x32, "restored shared block and private tail");
  }
  uint8_t state{};
  CheckCuda(cudaMemcpy(&state, a.swa_kv, 1, cudaMemcpyDeviceToHost));
  Require(state == 0x56, "deduplicated checkpoints retain separate fixed images");
  cache.SaveHost(probe, a, 0, logits, nullptr);
  Require(!cache.Match(prefix).matched_tokens && cache.stats().host_blocks_used == 2,
          "fixed-slot LRU preserves shared block referenced by surviving checkpoint");
}
bool HasDevice() {
  int count = 0;
  auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return false;
  CheckCuda(status);
  return count > 0;
}
}  // namespace
int main() {
  try {
    ZeroSnapshotsLiveContinuation();
    WatermarkAndLogits();
    Pinning();
    Eviction();
    HostPolicy();
    BlockPressure();
    HostSlotTiesAndChainedHashes();
    if (HasDevice()) {
      DraftSnapshot();
      HostDedupTransfers();
      for (auto fmt : {FLINT_KV_NVFP4, FLINT_KV_BF16}) {
        BlockRoundTrip(fmt);
        HostTransfers(fmt);
      }
    } else {
      std::cout << "Prefix policy passed. GPU checks skipped (no CUDA device).\n";
    }
    return 0;
  } catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}

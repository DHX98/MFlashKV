#pragma once

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mflashkv_shm {

constexpr uint64_t kShmMagic = 0x4D464B5653484D33ULL; // "MFKVSHM3"
constexpr uint32_t kShmVersion = 3;
constexpr uint32_t kNumShards = 64;
constexpr uint32_t kSlotsPerShard = 32768; // 64 * 32768 = 2,097,152 slots
constexpr uint32_t kShardMask = kSlotsPerShard - 1;
constexpr uint64_t kDefaultStartBlock = 1024;
constexpr uint64_t kDefaultMaxBlocks = 850000000ULL;
constexpr uint32_t kMaxFreeNodes = 524288;
constexpr uint32_t kNumSizeBuckets = 32;
constexpr uint32_t kMaxWorkers = 16;
constexpr uint32_t kMaxDisks = 8;

constexpr uint32_t kStateEmpty = 0;
constexpr uint32_t kStateInflight = 1;
constexpr uint32_t kStateCommitted = 2;
constexpr uint32_t kStateTombstone = 3;

// Bit layout inside MetaSlot::meta (32 bits, preserving sizeof(MetaSlot) == 32):
//   bits  0..1 : state (2 bits)
//   bit   2    : clock_ref (1 bit)
//   bits  3..15: active_readers (13 bits, up to 8191 concurrent pinned reads)
//   bits 16..31: alloc_epoch (16 bits)
constexpr uint32_t kStateMask = 0x3u;
constexpr uint32_t kRefBit = 0x4u;
constexpr uint32_t kReaderShift = 3u;
constexpr uint32_t kReaderMax = 0x1FFFu;
constexpr uint32_t kReaderMask = kReaderMax << kReaderShift;
constexpr uint32_t kEpochShift = 16u;
constexpr uint32_t kEpochMask = 0xFFFFu;

inline uint64_t monotonic_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

struct KeyHash128 {
    uint64_t h1;
    uint64_t h2;
};

inline uint64_t rotl64(uint64_t x, int8_t r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

inline KeyHash128 hash_key128(const char* data, size_t len) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(data);
    const size_t nblocks = len / 16;
    uint64_t h1 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(len);
    uint64_t h2 = 0xbf58476d1ce4e5b9ULL ^ (static_cast<uint64_t>(len) << 32);
    const uint64_t c1 = 0x87c37b91114253d5ULL;
    const uint64_t c2 = 0x4cf5ad432745937fULL;

    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1, k2;
        std::memcpy(&k1, bytes + i * 16, 8);
        std::memcpy(&k2, bytes + i * 16 + 8, 8);
        k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
        k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
    }

    const uint8_t* tail = bytes + nblocks * 16;
    uint64_t k1 = 0, k2 = 0;
    switch (len & 15) {
        case 15: k2 ^= uint64_t(tail[14]) << 48; [[fallthrough]];
        case 14: k2 ^= uint64_t(tail[13]) << 40; [[fallthrough]];
        case 13: k2 ^= uint64_t(tail[12]) << 32; [[fallthrough]];
        case 12: k2 ^= uint64_t(tail[11]) << 24; [[fallthrough]];
        case 11: k2 ^= uint64_t(tail[10]) << 16; [[fallthrough]];
        case 10: k2 ^= uint64_t(tail[9]) << 8;   [[fallthrough]];
        case 9:  k2 ^= uint64_t(tail[8]); k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
        case 8:  k1 ^= uint64_t(tail[7]) << 56; [[fallthrough]];
        case 7:  k1 ^= uint64_t(tail[6]) << 48; [[fallthrough]];
        case 6:  k1 ^= uint64_t(tail[5]) << 40; [[fallthrough]];
        case 5:  k1 ^= uint64_t(tail[4]) << 32; [[fallthrough]];
        case 4:  k1 ^= uint64_t(tail[3]) << 24; [[fallthrough]];
        case 3:  k1 ^= uint64_t(tail[2]) << 16; [[fallthrough]];
        case 2:  k1 ^= uint64_t(tail[1]) << 8;  [[fallthrough]];
        case 1:  k1 ^= uint64_t(tail[0]); k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1; [[fallthrough]];
        default: break;
    }
    h1 ^= len; h2 ^= len;
    h1 += h2; h2 += h1;
    h1 = fmix64(h1); h2 = fmix64(h2);
    h1 += h2; h2 += h1;
    if (h1 == 0 && h2 == 0) h1 = 1;
    return {h1, h2};
}

struct alignas(32) MetaSlot {
    uint64_t h1;
    uint64_t h2;
    uint64_t start_block;
    uint32_t num_blocks;
    std::atomic<uint32_t> meta;

    uint32_t state() const { return meta.load(std::memory_order_relaxed) & kStateMask; }
    bool ref_bit() const { return (meta.load(std::memory_order_relaxed) & kRefBit) != 0; }
    uint32_t active_readers() const { return (meta.load(std::memory_order_relaxed) & kReaderMask) >> kReaderShift; }
    uint32_t epoch() const { return (meta.load(std::memory_order_relaxed) >> kEpochShift) & kEpochMask; }

    void clear_ref() { meta.fetch_and(~kRefBit, std::memory_order_relaxed); }

    bool pin_reader() {
        uint32_t cur = meta.load(std::memory_order_relaxed);
        uint32_t readers = (cur & kReaderMask) >> kReaderShift;
        if (readers >= kReaderMax) return false;
        uint32_t next = (cur & ~kReaderMask) | ((readers + 1u) << kReaderShift) | kRefBit;
        meta.store(next, std::memory_order_relaxed);
        return true;
    }

    bool unpin_reader() {
        uint32_t cur = meta.load(std::memory_order_relaxed);
        uint32_t readers = (cur & kReaderMask) >> kReaderShift;
        if (readers == 0) return false;
        uint32_t next = (cur & ~kReaderMask) | ((readers - 1u) << kReaderShift);
        meta.store(next, std::memory_order_relaxed);
        return true;
    }

    void set_meta(uint32_t st, bool ref, uint32_t ep) {
        uint32_t packed = (st & kStateMask) | (ref ? kRefBit : 0u) | ((ep & kEpochMask) << kEpochShift);
        meta.store(packed, std::memory_order_relaxed);
    }
};
static_assert(sizeof(MetaSlot) == 32, "MetaSlot must remain 32 bytes");

struct FreeExtentNode {
    uint64_t start_block;
    uint32_t num_blocks;
    uint32_t next; // index + 1 (0 = null)
};
static_assert(sizeof(FreeExtentNode) == 16);

struct SizeBucket {
    uint32_t num_blocks;
    uint32_t head;
};

struct alignas(64) PollEpochControl {
    std::atomic<uint64_t> epoch_ns;
    std::atomic<uint64_t> last_update_ns;
    std::atomic<uint64_t> epoch_updates;
};

struct alignas(128) WorkerShmStats {
    std::atomic<uint64_t> active;
    std::atomic<uint64_t> device_id;
    std::atomic<uint64_t> physical_device;
    std::atomic<uint64_t> read_links;
    std::atomic<uint64_t> write_links;
    std::atomic<uint64_t> get_calls;
    std::atomic<uint64_t> get_keys;
    std::atomic<uint64_t> get_bytes;
    std::atomic<uint64_t> get_pages;
    std::atomic<uint64_t> get_zc_pages;
    std::atomic<uint64_t> get_us;
    std::atomic<uint64_t> put_calls;
    std::atomic<uint64_t> put_keys;
    std::atomic<uint64_t> put_bytes;
    std::atomic<uint64_t> put_pages;
    std::atomic<uint64_t> put_zc_pages;
    std::atomic<uint64_t> put_us;
    std::atomic<uint64_t> io_errors;
    std::atomic<uint64_t> poll_loops;
    std::atomic<uint64_t> poll_aligned_loops;
    std::atomic<uint64_t> poll_sleep_us;
    std::atomic<uint64_t> small_fast_puts;
    char npu_eid[64];
};

struct alignas(64) ShardHeader {
    pthread_mutex_t mu; // PTHREAD_PROCESS_SHARED + PTHREAD_MUTEX_ROBUST
    uint32_t live_count;
    uint32_t tombstone_count;
    uint32_t clock_hand;
    uint32_t pad;
};

struct ShmRegion {
    uint64_t magic;
    uint32_t version;
    std::atomic<uint32_t> ready;
    uint64_t start_block;
    uint64_t max_blocks;

    pthread_mutex_t alloc_mu;
    uint64_t next_block;
    uint64_t epoch;
    uint64_t clear_epoch;
    uint64_t committed_keys;
    uint64_t inflight_keys;
    uint64_t committed_blocks;
    uint64_t inflight_blocks;
    uint64_t free_blocks_total;
    uint32_t free_node_pool_head;
    uint32_t free_node_bump;
    uint32_t overflow_free_head;
    uint32_t evict_shard_cursor;
    SizeBucket size_buckets[kNumSizeBuckets];

    std::atomic<uint64_t> exists_calls;
    std::atomic<uint64_t> exists_keys;
    std::atomic<uint64_t> exists_hits;
    std::atomic<uint64_t> exists_misses;
    std::atomic<uint64_t> put_calls;
    std::atomic<uint64_t> put_allocs;
    std::atomic<uint64_t> put_dups;
    std::atomic<uint64_t> put_commits;
    std::atomic<uint64_t> put_aborts;
    std::atomic<uint64_t> put_stale_commits;
    std::atomic<uint64_t> put_oom;
    std::atomic<uint64_t> put_bytes;
    std::atomic<uint64_t> get_calls;
    std::atomic<uint64_t> get_hits;
    std::atomic<uint64_t> get_misses;
    std::atomic<uint64_t> get_bytes;
    std::atomic<uint64_t> pinned_readers_total;
    std::atomic<uint64_t> evict_skipped_pinned;
    std::atomic<uint64_t> evicted_keys;
    std::atomic<uint64_t> evicted_blocks;
    std::atomic<uint64_t> reused_allocs;
    std::atomic<uint64_t> recovered_dead_locks;

    PollEpochControl poll_ctrl;
    WorkerShmStats workers[kMaxWorkers];
    ShardHeader shards[kNumShards];
    FreeExtentNode free_nodes[kMaxFreeNodes];
    MetaSlot slots[kNumShards][kSlotsPerShard];
};

class RobustLockGuard {
public:
    RobustLockGuard(pthread_mutex_t* mu, std::atomic<uint64_t>* recovered_counter)
        : mu_(mu) {
        int rc = pthread_mutex_lock(mu_);
        if (rc == EOWNERDEAD) {
            pthread_mutex_consistent(mu_);
            if (recovered_counter) {
                recovered_counter->fetch_add(1, std::memory_order_relaxed);
            }
        } else if (rc != 0) {
            throw std::runtime_error("pthread_mutex_lock failed: " + std::to_string(rc));
        }
    }
    ~RobustLockGuard() {
        if (mu_) pthread_mutex_unlock(mu_);
    }
    RobustLockGuard(const RobustLockGuard&) = delete;
    RobustLockGuard& operator=(const RobustLockGuard&) = delete;

private:
    pthread_mutex_t* mu_;
};

class ShmMetaClient {
public:
    ShmMetaClient(const std::string& shm_name = "/mflashkv_meta",
                  uint64_t max_blocks = kDefaultMaxBlocks,
                  bool reset = false)
        : shm_name_(normalize_name(shm_name)) {
        open_or_create(max_blocks, reset);
    }

    ~ShmMetaClient() { close(); }
    ShmMetaClient(const ShmMetaClient&) = delete;
    ShmMetaClient& operator=(const ShmMetaClient&) = delete;

    const std::string& shm_name() const { return shm_name_; }
    ShmRegion* region() const { return reg_; }

    void close() {
        if (reg_ && reg_ != MAP_FAILED) {
            munmap(reg_, sizeof(ShmRegion));
            reg_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void exists_batch(const KeyHash128* hashes, size_t n, int* out_exists) {
        if (n == 0) return;
        std::vector<uint32_t> shard_buckets[kNumShards];
        for (size_t i = 0; i < n; ++i) {
            shard_buckets[hashes[i].h1 & (kNumShards - 1)].push_back(static_cast<uint32_t>(i));
        }
        uint64_t hits = 0;
        for (uint32_t s = 0; s < kNumShards; ++s) {
            const auto& bucket = shard_buckets[s];
            if (bucket.empty()) continue;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            for (uint32_t idx : bucket) {
                int slot = find_slot_locked(s, hashes[idx]);
                if (slot >= 0 && reg_->slots[s][slot].state() == kStateCommitted) {
                    out_exists[idx] = 1;
                    hits++;
                } else {
                    out_exists[idx] = 0;
                }
            }
        }
        reg_->exists_calls.fetch_add(1, std::memory_order_relaxed);
        reg_->exists_keys.fetch_add(n, std::memory_order_relaxed);
        reg_->exists_hits.fetch_add(hits, std::memory_order_relaxed);
        reg_->exists_misses.fetch_add(n - hits, std::memory_order_relaxed);
    }

    // Pins each hit slot (active_readers++) so eviction cannot overwrite its LBA extent
    // until release_get_batch() unpins it.
    void lookup_get_batch(const KeyHash128* hashes, size_t n, int64_t* out_lbas, uint32_t* out_nblocks) {
        if (n == 0) return;
        std::vector<uint32_t> shard_buckets[kNumShards];
        for (size_t i = 0; i < n; ++i) {
            shard_buckets[hashes[i].h1 & (kNumShards - 1)].push_back(static_cast<uint32_t>(i));
        }
        uint64_t hits = 0, hit_bytes = 0;
        for (uint32_t s = 0; s < kNumShards; ++s) {
            const auto& bucket = shard_buckets[s];
            if (bucket.empty()) continue;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            for (uint32_t idx : bucket) {
                int slot = find_slot_locked(s, hashes[idx]);
                if (slot >= 0 && reg_->slots[s][slot].state() == kStateCommitted) {
                    auto& sl = reg_->slots[s][slot];
                    if (sl.pin_reader()) {
                        out_lbas[idx] = static_cast<int64_t>(sl.start_block);
                        if (out_nblocks) out_nblocks[idx] = sl.num_blocks;
                        hits++;
                        hit_bytes += uint64_t(sl.num_blocks) * 4096ULL;
                        continue;
                    }
                }
                out_lbas[idx] = -1;
                if (out_nblocks) out_nblocks[idx] = 0;
            }
        }
        if (hits > 0) reg_->pinned_readers_total.fetch_add(hits, std::memory_order_relaxed);
        reg_->get_calls.fetch_add(1, std::memory_order_relaxed);
        reg_->get_hits.fetch_add(hits, std::memory_order_relaxed);
        reg_->get_misses.fetch_add(n - hits, std::memory_order_relaxed);
        reg_->get_bytes.fetch_add(hit_bytes, std::memory_order_relaxed);
    }

    void release_get_batch(const KeyHash128* hashes, size_t n) {
        if (n == 0) return;
        std::vector<uint32_t> shard_buckets[kNumShards];
        for (size_t i = 0; i < n; ++i) {
            shard_buckets[hashes[i].h1 & (kNumShards - 1)].push_back(static_cast<uint32_t>(i));
        }
        uint64_t released = 0;
        for (uint32_t s = 0; s < kNumShards; ++s) {
            const auto& bucket = shard_buckets[s];
            if (bucket.empty()) continue;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            for (uint32_t idx : bucket) {
                int slot = find_slot_locked(s, hashes[idx]);
                if (slot >= 0 && reg_->slots[s][slot].unpin_reader()) {
                    released++;
                }
            }
        }
        if (released > 0) reg_->pinned_readers_total.fetch_sub(released, std::memory_order_relaxed);
    }

    uint32_t alloc_put_batch(const KeyHash128* hashes, const uint32_t* nblocks, size_t n, int64_t* out_lbas) {
        if (n == 0) return 0;
        std::vector<uint32_t> shard_buckets[kNumShards];
        for (size_t i = 0; i < n; ++i) {
            out_lbas[i] = -1;
            if (nblocks[i] == 0) continue;
            shard_buckets[hashes[i].h1 & (kNumShards - 1)].push_back(static_cast<uint32_t>(i));
        }

        uint32_t alloc_epoch = 0;
        {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            alloc_epoch = static_cast<uint32_t>((++reg_->epoch) & kEpochMask);
            if (alloc_epoch == 0) alloc_epoch = static_cast<uint32_t>((++reg_->epoch) & kEpochMask);
        }

        struct PendingInsert {
            uint32_t req_idx;
            uint32_t shard;
            uint32_t nb;
        };
        std::vector<PendingInsert> need_alloc;
        need_alloc.reserve(n);
        uint64_t dups = 0, ooms = 0;

        for (uint32_t s = 0; s < kNumShards; ++s) {
            const auto& bucket = shard_buckets[s];
            if (bucket.empty()) continue;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            for (uint32_t idx : bucket) {
                if (find_slot_locked(s, hashes[idx]) >= 0) {
                    dups++;
                    continue;
                }
                int ins = insert_slot_locked(s, hashes[idx], 0, nblocks[idx], kStateInflight, alloc_epoch);
                if (ins < 0) {
                    out_lbas[idx] = -2;
                    ooms++;
                    continue;
                }
                need_alloc.push_back({idx, s, nblocks[idx]});
            }
        }

        if (need_alloc.empty()) {
            reg_->put_calls.fetch_add(1, std::memory_order_relaxed);
            reg_->put_dups.fetch_add(dups, std::memory_order_relaxed);
            reg_->put_oom.fetch_add(ooms, std::memory_order_relaxed);
            return alloc_epoch;
        }

        std::vector<int64_t> assigned(need_alloc.size(), -1);
        uint64_t alloc_ok = 0, alloc_blocks = 0, reused = 0;

        for (size_t attempt = 0; attempt < 3; ++attempt) {
            bool any_missing = false;
            uint64_t missing_blocks = 0;
            {
                RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
                for (size_t i = 0; i < need_alloc.size(); ++i) {
                    if (assigned[i] >= 0) continue;
                    uint32_t nb = need_alloc[i].nb;
                    bool was_reused = false;
                    int64_t sb = alloc_extent_locked(nb, was_reused);
                    if (sb >= 0) {
                        assigned[i] = sb;
                        alloc_ok++;
                        alloc_blocks += nb;
                        if (was_reused) reused++;
                    } else {
                        any_missing = true;
                        missing_blocks += nb;
                    }
                }
            }
            if (!any_missing) break;
            if (evict_committed_blocks(missing_blocks + 65536ULL) == 0) break;
        }

        {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            reg_->inflight_keys += alloc_ok;
            reg_->inflight_blocks += alloc_blocks;
        }

        std::vector<std::pair<uint64_t, uint32_t>> leaked_extents;
        uint64_t dropped_keys = 0, dropped_blocks = 0;
        size_t pos = 0;
        while (pos < need_alloc.size()) {
            uint32_t s = need_alloc[pos].shard;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            while (pos < need_alloc.size() && need_alloc[pos].shard == s) {
                const auto& p = need_alloc[pos];
                int cur_slot = find_slot_locked(s, hashes[p.req_idx]);
                if (cur_slot >= 0) {
                    auto& sl = reg_->slots[s][cur_slot];
                    if (assigned[pos] >= 0 && sl.state() == kStateInflight && sl.epoch() == alloc_epoch) {
                        sl.start_block = static_cast<uint64_t>(assigned[pos]);
                        out_lbas[p.req_idx] = assigned[pos];
                        pos++;
                        continue;
                    }
                    if (sl.state() == kStateInflight && sl.epoch() == alloc_epoch) {
                        sl.set_meta(kStateTombstone, false, 0);
                        reg_->shards[s].live_count--;
                        reg_->shards[s].tombstone_count++;
                    }
                }
                if (assigned[pos] >= 0) {
                    leaked_extents.push_back({static_cast<uint64_t>(assigned[pos]), p.nb});
                    dropped_keys++;
                    dropped_blocks += p.nb;
                }
                out_lbas[p.req_idx] = -2;
                ooms++;
                pos++;
            }
        }

        if (!leaked_extents.empty()) {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            reg_->inflight_keys = (reg_->inflight_keys >= dropped_keys) ? (reg_->inflight_keys - dropped_keys) : 0;
            reg_->inflight_blocks = (reg_->inflight_blocks >= dropped_blocks) ? (reg_->inflight_blocks - dropped_blocks) : 0;
            for (const auto& ex : leaked_extents) add_free_extent_locked(ex.first, ex.second);
        }

        reg_->put_calls.fetch_add(1, std::memory_order_relaxed);
        reg_->put_allocs.fetch_add(alloc_ok, std::memory_order_relaxed);
        reg_->put_dups.fetch_add(dups, std::memory_order_relaxed);
        reg_->put_oom.fetch_add(ooms, std::memory_order_relaxed);
        reg_->reused_allocs.fetch_add(reused, std::memory_order_relaxed);
        return alloc_epoch;
    }

    void commit_put_batch(const KeyHash128* hashes, const uint8_t* ok_flags, size_t n, uint32_t alloc_epoch) {
        if (n == 0) return;
        std::vector<uint32_t> shard_buckets[kNumShards];
        for (size_t i = 0; i < n; ++i) {
            shard_buckets[hashes[i].h1 & (kNumShards - 1)].push_back(static_cast<uint32_t>(i));
        }

        uint64_t commits = 0, commit_blocks = 0, aborts = 0, abort_blocks = 0, stale = 0;
        std::vector<std::pair<uint64_t, uint32_t>> to_free;

        for (uint32_t s = 0; s < kNumShards; ++s) {
            const auto& bucket = shard_buckets[s];
            if (bucket.empty()) continue;
            RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
            for (uint32_t idx : bucket) {
                int slot = find_slot_locked(s, hashes[idx]);
                if (slot < 0) { stale++; continue; }
                auto& sl = reg_->slots[s][slot];
                if (sl.state() != kStateInflight || sl.epoch() != alloc_epoch) { stale++; continue; }
                if (ok_flags[idx]) {
                    sl.set_meta(kStateCommitted, true, alloc_epoch);
                    commits++;
                    commit_blocks += sl.num_blocks;
                } else {
                    if (sl.start_block >= reg_->start_block) {
                        to_free.push_back({sl.start_block, sl.num_blocks});
                    }
                    abort_blocks += sl.num_blocks;
                    aborts++;
                    sl.set_meta(kStateTombstone, false, 0);
                    reg_->shards[s].live_count--;
                    reg_->shards[s].tombstone_count++;
                }
            }
        }

        {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            uint64_t done_keys = commits + aborts;
            uint64_t done_blocks = commit_blocks + abort_blocks;
            reg_->inflight_keys = (reg_->inflight_keys >= done_keys) ? (reg_->inflight_keys - done_keys) : 0;
            reg_->inflight_blocks = (reg_->inflight_blocks >= done_blocks) ? (reg_->inflight_blocks - done_blocks) : 0;
            reg_->committed_keys += commits;
            reg_->committed_blocks += commit_blocks;
            for (const auto& ex : to_free) add_free_extent_locked(ex.first, ex.second);
        }

        reg_->put_commits.fetch_add(commits, std::memory_order_relaxed);
        reg_->put_aborts.fetch_add(aborts, std::memory_order_relaxed);
        reg_->put_stale_commits.fetch_add(stale, std::memory_order_relaxed);
        reg_->put_bytes.fetch_add(commit_blocks * 4096ULL, std::memory_order_relaxed);
    }

    void clear() {
        for (uint32_t s = 0; s < kNumShards; ++s) {
            int rc = pthread_mutex_lock(&reg_->shards[s].mu);
            if (rc == EOWNERDEAD) {
                pthread_mutex_consistent(&reg_->shards[s].mu);
                reg_->recovered_dead_locks.fetch_add(1, std::memory_order_relaxed);
            }
        }
        {
            RobustLockGuard alk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            for (uint32_t s = 0; s < kNumShards; ++s) {
                std::memset(static_cast<void*>(reg_->slots[s]), 0, sizeof(reg_->slots[s]));
                reg_->shards[s].live_count = 0;
                reg_->shards[s].tombstone_count = 0;
                reg_->shards[s].clock_hand = 0;
            }
            reg_->epoch++;
            reg_->clear_epoch = reg_->epoch;
            reg_->next_block = reg_->start_block;
            reg_->committed_keys = 0;
            reg_->inflight_keys = 0;
            reg_->committed_blocks = 0;
            reg_->inflight_blocks = 0;
            reg_->free_blocks_total = 0;
            reg_->free_node_pool_head = 0;
            reg_->free_node_bump = 0;
            reg_->overflow_free_head = 0;
            reg_->evict_shard_cursor = 0;
            reg_->pinned_readers_total.store(0, std::memory_order_relaxed);
            std::memset(reg_->size_buckets, 0, sizeof(reg_->size_buckets));
        }
        for (int s = int(kNumShards) - 1; s >= 0; --s) {
            pthread_mutex_unlock(&reg_->shards[s].mu);
        }
    }

    void reset_stats() {
        reg_->exists_calls = 0; reg_->exists_keys = 0; reg_->exists_hits = 0; reg_->exists_misses = 0;
        reg_->put_calls = 0; reg_->put_allocs = 0; reg_->put_dups = 0; reg_->put_commits = 0;
        reg_->put_aborts = 0; reg_->put_stale_commits = 0; reg_->put_oom = 0; reg_->put_bytes = 0;
        reg_->get_calls = 0; reg_->get_hits = 0; reg_->get_misses = 0; reg_->get_bytes = 0;
        reg_->evict_skipped_pinned = 0; reg_->evicted_keys = 0; reg_->evicted_blocks = 0;
        reg_->reused_allocs = 0; reg_->recovered_dead_locks = 0;
        for (uint32_t i = 0; i < kMaxWorkers; ++i) {
            if (reg_->workers[i].active.load(std::memory_order_relaxed)) {
                auto& w = reg_->workers[i];
                w.get_calls = 0; w.get_keys = 0; w.get_bytes = 0; w.get_pages = 0; w.get_zc_pages = 0; w.get_us = 0;
                w.put_calls = 0; w.put_keys = 0; w.put_bytes = 0; w.put_pages = 0; w.put_zc_pages = 0; w.put_us = 0;
                w.io_errors = 0; w.poll_loops = 0; w.poll_aligned_loops = 0; w.poll_sleep_us = 0; w.small_fast_puts = 0;
            }
        }
    }

    WorkerShmStats* register_worker(int slot_idx, int device_id, int phy_dev,
                                    uint64_t read_links, uint64_t write_links,
                                    const std::string& npu_eid) {
        if (slot_idx < 0 || slot_idx >= static_cast<int>(kMaxWorkers)) return nullptr;
        auto& w = reg_->workers[slot_idx];
        w.device_id.store(static_cast<uint64_t>(device_id), std::memory_order_relaxed);
        w.physical_device.store(static_cast<uint64_t>(phy_dev), std::memory_order_relaxed);
        w.read_links.store(read_links, std::memory_order_relaxed);
        w.write_links.store(write_links, std::memory_order_relaxed);
        std::memset(w.npu_eid, 0, sizeof(w.npu_eid));
        std::strncpy(w.npu_eid, npu_eid.c_str(), sizeof(w.npu_eid) - 1);
        w.active.store(1, std::memory_order_release);
        return &w;
    }

private:
    static std::string normalize_name(const std::string& name) {
        if (name.empty()) return "/mflashkv_meta";
        if (name.rfind("/dev/shm/", 0) == 0) return "/" + name.substr(9);
        if (name[0] != '/') return "/" + name;
        return name;
    }

    static void init_robust_mutex(pthread_mutex_t* mu) {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setpshared(&mattr, PTHREAD_PROCESS_SHARED);
        pthread_mutexattr_setrobust(&mattr, PTHREAD_MUTEX_ROBUST);
        pthread_mutex_init(mu, &mattr);
        pthread_mutexattr_destroy(&mattr);
    }

    void open_or_create(uint64_t max_blocks, bool reset) {
        std::string lock_path = "/dev/shm/" + shm_name_.substr(1) + ".initlock";
        int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
        if (lfd < 0) throw std::runtime_error("Failed to open SHM initlock: " + lock_path);
        if (::flock(lfd, LOCK_EX) != 0) {
            ::close(lfd);
            throw std::runtime_error("flock failed on " + lock_path);
        }

        if (reset) shm_unlink(shm_name_.c_str());

        fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
        if (fd_ < 0) {
            ::flock(lfd, LOCK_UN); ::close(lfd);
            throw std::runtime_error("shm_open failed for " + shm_name_ + ": " + std::strerror(errno));
        }

        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            ::close(fd_); fd_ = -1;
            ::flock(lfd, LOCK_UN); ::close(lfd);
            throw std::runtime_error("fstat failed on SHM");
        }

        bool need_init = (static_cast<size_t>(st.st_size) != sizeof(ShmRegion));
        if (need_init && ftruncate(fd_, sizeof(ShmRegion)) != 0) {
            ::close(fd_); fd_ = -1;
            ::flock(lfd, LOCK_UN); ::close(lfd);
            throw std::runtime_error("ftruncate failed on SHM");
        }

        void* ptr = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd_); fd_ = -1;
            ::flock(lfd, LOCK_UN); ::close(lfd);
            throw std::runtime_error("mmap failed on SHM");
        }
        reg_ = static_cast<ShmRegion*>(ptr);

        if (need_init || reg_->magic != kShmMagic || reg_->version != kShmVersion ||
            reg_->ready.load(std::memory_order_acquire) != 2u) {
            std::memset(static_cast<void*>(reg_), 0, sizeof(ShmRegion));
            reg_->magic = kShmMagic;
            reg_->version = kShmVersion;
            reg_->start_block = kDefaultStartBlock;
            reg_->max_blocks = max_blocks > kDefaultStartBlock ? max_blocks : kDefaultMaxBlocks;
            reg_->next_block = reg_->start_block;
            reg_->poll_ctrl.epoch_ns.store(3000000ULL, std::memory_order_relaxed);
            init_robust_mutex(&reg_->alloc_mu);
            for (uint32_t s = 0; s < kNumShards; ++s) {
                init_robust_mutex(&reg_->shards[s].mu);
            }
            reg_->ready.store(2u, std::memory_order_release);
        }

        ::flock(lfd, LOCK_UN);
        ::close(lfd);
    }

    int find_slot_locked(uint32_t shard, const KeyHash128& h) const {
        const auto* tbl = reg_->slots[shard];
        uint32_t pos = static_cast<uint32_t>(h.h2) & kShardMask;
        for (uint32_t probe = 0; probe < kSlotsPerShard; ++probe) {
            const auto& sl = tbl[pos];
            uint32_t st = sl.state();
            if (st == kStateEmpty) return -1;
            if ((st == kStateCommitted || st == kStateInflight) && sl.h1 == h.h1 && sl.h2 == h.h2) {
                return static_cast<int>(pos);
            }
            pos = (pos + 1u) & kShardMask;
        }
        return -1;
    }

    int insert_slot_locked(uint32_t shard, const KeyHash128& h, uint64_t start_block,
                           uint32_t num_blocks, uint32_t st, uint32_t epoch) {
        auto& sh = reg_->shards[shard];
        if (sh.live_count + sh.tombstone_count > (kSlotsPerShard * 7) / 8 && sh.tombstone_count > 1024) {
            rehash_shard_locked(shard);
        }
        if (sh.live_count >= (kSlotsPerShard * 7) / 8) return -1;
        auto* tbl = reg_->slots[shard];
        uint32_t pos = static_cast<uint32_t>(h.h2) & kShardMask;
        int first_tomb = -1;
        for (uint32_t probe = 0; probe < kSlotsPerShard; ++probe) {
            auto& sl = tbl[pos];
            uint32_t cur = sl.state();
            if (cur == kStateEmpty) {
                int target = (first_tomb >= 0) ? first_tomb : static_cast<int>(pos);
                auto& dst = tbl[target];
                if (first_tomb >= 0) sh.tombstone_count--;
                dst.h1 = h.h1;
                dst.h2 = h.h2;
                dst.start_block = start_block;
                dst.num_blocks = num_blocks;
                dst.set_meta(st, true, epoch);
                sh.live_count++;
                return target;
            }
            if (cur == kStateTombstone && first_tomb < 0) first_tomb = static_cast<int>(pos);
            pos = (pos + 1u) & kShardMask;
        }
        return -1;
    }

    void rehash_shard_locked(uint32_t shard) {
        struct RawSlot { uint64_t h1, h2, sb; uint32_t nb, meta; };
        std::vector<RawSlot> live;
        auto* tbl = reg_->slots[shard];
        live.reserve(reg_->shards[shard].live_count);
        for (uint32_t i = 0; i < kSlotsPerShard; ++i) {
            uint32_t st = tbl[i].state();
            if (st == kStateCommitted || st == kStateInflight) {
                live.push_back({tbl[i].h1, tbl[i].h2, tbl[i].start_block, tbl[i].num_blocks,
                                tbl[i].meta.load(std::memory_order_relaxed)});
            }
        }
        std::memset(static_cast<void*>(tbl), 0, sizeof(reg_->slots[shard]));
        reg_->shards[shard].live_count = 0;
        reg_->shards[shard].tombstone_count = 0;
        for (const auto& item : live) {
            uint32_t pos = static_cast<uint32_t>(item.h2) & kShardMask;
            while (tbl[pos].state() != kStateEmpty) pos = (pos + 1u) & kShardMask;
            tbl[pos].h1 = item.h1;
            tbl[pos].h2 = item.h2;
            tbl[pos].start_block = item.sb;
            tbl[pos].num_blocks = item.nb;
            tbl[pos].meta.store(item.meta, std::memory_order_relaxed);
            reg_->shards[shard].live_count++;
        }
    }

    uint32_t alloc_free_node_locked() {
        if (reg_->free_node_pool_head != 0) {
            uint32_t idx = reg_->free_node_pool_head - 1;
            reg_->free_node_pool_head = reg_->free_nodes[idx].next;
            reg_->free_nodes[idx].next = 0;
            return idx + 1;
        }
        if (reg_->free_node_bump < kMaxFreeNodes) {
            uint32_t idx = reg_->free_node_bump++;
            reg_->free_nodes[idx].next = 0;
            return idx + 1;
        }
        return 0;
    }

    void release_free_node_locked(uint32_t node_id) {
        if (!node_id) return;
        uint32_t idx = node_id - 1;
        reg_->free_nodes[idx].next = reg_->free_node_pool_head;
        reg_->free_node_pool_head = node_id;
    }

    void add_free_extent_locked(uint64_t sb, uint32_t nb) {
        if (nb == 0) return;
        uint32_t nid = alloc_free_node_locked();
        if (!nid) return;
        auto& node = reg_->free_nodes[nid - 1];
        node.start_block = sb;
        node.num_blocks = nb;
        reg_->free_blocks_total += nb;

        int empty_slot = -1;
        for (uint32_t i = 0; i < kNumSizeBuckets; ++i) {
            if (reg_->size_buckets[i].num_blocks == nb) {
                node.next = reg_->size_buckets[i].head;
                reg_->size_buckets[i].head = nid;
                return;
            }
            if (reg_->size_buckets[i].num_blocks == 0 && empty_slot < 0) empty_slot = int(i);
        }
        if (empty_slot >= 0) {
            reg_->size_buckets[empty_slot].num_blocks = nb;
            node.next = 0;
            reg_->size_buckets[empty_slot].head = nid;
            return;
        }
        node.next = reg_->overflow_free_head;
        reg_->overflow_free_head = nid;
    }

    int64_t alloc_extent_locked(uint32_t nb, bool& was_reused) {
        was_reused = false;
        for (uint32_t i = 0; i < kNumSizeBuckets; ++i) {
            if (reg_->size_buckets[i].num_blocks == nb && reg_->size_buckets[i].head != 0) {
                uint32_t nid = reg_->size_buckets[i].head;
                auto& node = reg_->free_nodes[nid - 1];
                uint64_t sb = node.start_block;
                reg_->size_buckets[i].head = node.next;
                release_free_node_locked(nid);
                reg_->free_blocks_total = (reg_->free_blocks_total >= nb) ? (reg_->free_blocks_total - nb) : 0;
                was_reused = true;
                return static_cast<int64_t>(sb);
            }
        }
        if (reg_->next_block + nb <= reg_->max_blocks) {
            uint64_t sb = reg_->next_block;
            reg_->next_block += nb;
            return static_cast<int64_t>(sb);
        }
        for (uint32_t i = 0; i < kNumSizeBuckets; ++i) {
            if (reg_->size_buckets[i].num_blocks > nb && reg_->size_buckets[i].head != 0) {
                uint32_t nid = reg_->size_buckets[i].head;
                auto& node = reg_->free_nodes[nid - 1];
                uint64_t sb = node.start_block;
                uint32_t rem = node.num_blocks - nb;
                reg_->size_buckets[i].head = node.next;
                release_free_node_locked(nid);
                reg_->free_blocks_total = (reg_->free_blocks_total >= (nb + rem)) ? (reg_->free_blocks_total - (nb + rem)) : 0;
                if (rem > 0) add_free_extent_locked(sb + nb, rem);
                was_reused = true;
                return static_cast<int64_t>(sb);
            }
        }
        uint32_t prev = 0, cur = reg_->overflow_free_head;
        while (cur != 0) {
            auto& node = reg_->free_nodes[cur - 1];
            if (node.num_blocks >= nb) {
                uint64_t sb = node.start_block;
                uint32_t rem = node.num_blocks - nb;
                if (prev == 0) reg_->overflow_free_head = node.next;
                else reg_->free_nodes[prev - 1].next = node.next;
                release_free_node_locked(cur);
                reg_->free_blocks_total = (reg_->free_blocks_total >= (nb + rem)) ? (reg_->free_blocks_total - (nb + rem)) : 0;
                if (rem > 0) add_free_extent_locked(sb + nb, rem);
                was_reused = true;
                return static_cast<int64_t>(sb);
            }
            prev = cur;
            cur = node.next;
        }
        return -1;
    }

    uint64_t evict_committed_blocks(uint64_t target_blocks) {
        uint64_t freed_blocks = 0, freed_keys = 0, skipped_pinned = 0;
        std::vector<std::pair<uint64_t, uint32_t>> evicted;
        evicted.reserve(256);

        uint32_t start_shard = 0;
        {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            start_shard = reg_->evict_shard_cursor;
        }

        for (uint32_t pass = 0; pass < 2 && freed_blocks < target_blocks; ++pass) {
            for (uint32_t step = 0; step < kNumShards && freed_blocks < target_blocks; ++step) {
                uint32_t s = (start_shard + step) & (kNumShards - 1);
                RobustLockGuard lk(&reg_->shards[s].mu, &reg_->recovered_dead_locks);
                auto& sh = reg_->shards[s];
                auto* tbl = reg_->slots[s];
                uint32_t hand = sh.clock_hand;
                for (uint32_t scan = 0; scan < kSlotsPerShard && freed_blocks < target_blocks; ++scan) {
                    auto& sl = tbl[hand];
                    hand = (hand + 1u) & kShardMask;
                    if (sl.state() != kStateCommitted) continue;
                    // Never evict an extent with active in-flight readers.
                    if (sl.active_readers() > 0) {
                        skipped_pinned++;
                        continue;
                    }
                    if (sl.ref_bit() && pass == 0) {
                        sl.clear_ref();
                        continue;
                    }
                    evicted.push_back({sl.start_block, sl.num_blocks});
                    freed_blocks += sl.num_blocks;
                    freed_keys++;
                    sl.set_meta(kStateTombstone, false, 0);
                    sh.live_count--;
                    sh.tombstone_count++;
                }
                sh.clock_hand = hand;
            }
        }

        if (skipped_pinned > 0) {
            reg_->evict_skipped_pinned.fetch_add(skipped_pinned, std::memory_order_relaxed);
        }
        if (freed_blocks > 0) {
            RobustLockGuard lk(&reg_->alloc_mu, &reg_->recovered_dead_locks);
            reg_->evict_shard_cursor = (start_shard + 1u) & (kNumShards - 1);
            reg_->committed_keys = (reg_->committed_keys >= freed_keys) ? (reg_->committed_keys - freed_keys) : 0;
            reg_->committed_blocks = (reg_->committed_blocks >= freed_blocks) ? (reg_->committed_blocks - freed_blocks) : 0;
            for (const auto& ex : evicted) add_free_extent_locked(ex.first, ex.second);
            reg_->evicted_keys.fetch_add(freed_keys, std::memory_order_relaxed);
            reg_->evicted_blocks.fetch_add(freed_blocks, std::memory_order_relaxed);
        }
        return freed_blocks;
    }

    std::string shm_name_;
    int fd_ = -1;
    ShmRegion* reg_ = nullptr;
};


inline uint32_t select_disk_for_hash(const KeyHash128& h, uint32_t num_disks) {
    return (num_disks <= 1u) ? 0u : static_cast<uint32_t>(h.h2 % num_disks);
}

// Per-disk independent POSIX SHM index and LBA allocator manager.
// When num_disks == 1, uses shm_name directly (100% compatible with single-disk SHM).
// When num_disks > 1, creates shm_name + "_d<idx>" per disk so each SSD owns an
// isolated LBA space, robust shard locks, active_readers pin table, and CLOCK evictor.
class MultiDiskShmMetaClient {
public:
    MultiDiskShmMetaClient(const std::string& shm_name = "/mflashkv_meta",
                           uint64_t max_blocks_per_disk = kDefaultMaxBlocks,
                           uint32_t num_disks = 1,
                           bool reset = false)
        : shm_name_(shm_name), num_disks_(num_disks) {
        if (num_disks_ == 0 || num_disks_ > kMaxDisks) {
            throw std::invalid_argument("num_disks must be in [1, " + std::to_string(kMaxDisks) + "]");
        }
        disks_.reserve(num_disks_);
        for (uint32_t d = 0; d < num_disks_; ++d) {
            std::string name = (num_disks_ == 1u) ? shm_name_ : (shm_name_ + "_d" + std::to_string(d));
            disks_.push_back(std::make_unique<ShmMetaClient>(name, max_blocks_per_disk, reset));
        }
    }

    uint32_t num_disks() const { return num_disks_; }
    const std::string& shm_name() const { return shm_name_; }
    ShmMetaClient& disk(uint32_t d) { return *disks_.at(d); }
    const ShmMetaClient& disk(uint32_t d) const { return *disks_.at(d); }
    ShmRegion* primary_region() const { return disks_.empty() ? nullptr : disks_[0]->region(); }

    void close() {
        for (auto& d : disks_) {
            if (d) d->close();
        }
    }

    void clear() {
        for (auto& d : disks_) d->clear();
    }

    void reset_stats() {
        for (auto& d : disks_) d->reset_stats();
    }

    void exists_batch(const KeyHash128* hashes, size_t n, int* out_exists) {
        if (n == 0) return;
        if (num_disks_ == 1u) {
            disks_[0]->exists_batch(hashes, n, out_exists);
            return;
        }
        std::vector<size_t> orig[kMaxDisks];
        std::vector<KeyHash128> sub_h[kMaxDisks];
        for (size_t i = 0; i < n; ++i) {
            uint32_t d = select_disk_for_hash(hashes[i], num_disks_);
            orig[d].push_back(i);
            sub_h[d].push_back(hashes[i]);
        }
        for (uint32_t d = 0; d < num_disks_; ++d) {
            if (orig[d].empty()) continue;
            std::vector<int> sub_out(orig[d].size(), 0);
            disks_[d]->exists_batch(sub_h[d].data(), sub_h[d].size(), sub_out.data());
            for (size_t k = 0; k < orig[d].size(); ++k) out_exists[orig[d][k]] = sub_out[k];
        }
    }

    void lookup_get_batch(const KeyHash128* hashes, size_t n,
                          uint8_t* out_disks, int64_t* out_lbas, uint32_t* out_nblocks) {
        if (n == 0) return;
        if (num_disks_ == 1u) {
            std::memset(out_disks, 0, n);
            disks_[0]->lookup_get_batch(hashes, n, out_lbas, out_nblocks);
            return;
        }
        std::vector<size_t> orig[kMaxDisks];
        std::vector<KeyHash128> sub_h[kMaxDisks];
        for (size_t i = 0; i < n; ++i) {
            uint32_t d = select_disk_for_hash(hashes[i], num_disks_);
            orig[d].push_back(i);
            sub_h[d].push_back(hashes[i]);
        }
        for (uint32_t d = 0; d < num_disks_; ++d) {
            if (orig[d].empty()) continue;
            std::vector<int64_t> sub_lbas(orig[d].size(), -1);
            std::vector<uint32_t> sub_nb(orig[d].size(), 0);
            disks_[d]->lookup_get_batch(sub_h[d].data(), sub_h[d].size(), sub_lbas.data(), sub_nb.data());
            for (size_t k = 0; k < orig[d].size(); ++k) {
                size_t idx = orig[d][k];
                out_disks[idx] = static_cast<uint8_t>(d);
                out_lbas[idx] = sub_lbas[k];
                if (out_nblocks) out_nblocks[idx] = sub_nb[k];
            }
        }
    }

    void release_get_batch(const KeyHash128* hashes, size_t n) {
        if (n == 0) return;
        if (num_disks_ == 1u) {
            disks_[0]->release_get_batch(hashes, n);
            return;
        }
        std::vector<KeyHash128> sub_h[kMaxDisks];
        for (size_t i = 0; i < n; ++i) {
            sub_h[select_disk_for_hash(hashes[i], num_disks_)].push_back(hashes[i]);
        }
        for (uint32_t d = 0; d < num_disks_; ++d) {
            if (!sub_h[d].empty()) disks_[d]->release_get_batch(sub_h[d].data(), sub_h[d].size());
        }
    }

    void alloc_put_batch(const KeyHash128* hashes, const uint32_t* nblocks, size_t n,
                         uint8_t* out_disks, int64_t* out_lbas, uint32_t out_epochs[kMaxDisks]) {
        std::memset(out_epochs, 0, sizeof(uint32_t) * kMaxDisks);
        if (n == 0) return;
        if (num_disks_ == 1u) {
            std::memset(out_disks, 0, n);
            out_epochs[0] = disks_[0]->alloc_put_batch(hashes, nblocks, n, out_lbas);
            return;
        }
        std::vector<size_t> orig[kMaxDisks];
        std::vector<KeyHash128> sub_h[kMaxDisks];
        std::vector<uint32_t> sub_nb[kMaxDisks];
        for (size_t i = 0; i < n; ++i) {
            uint32_t d = select_disk_for_hash(hashes[i], num_disks_);
            orig[d].push_back(i);
            sub_h[d].push_back(hashes[i]);
            sub_nb[d].push_back(nblocks[i]);
        }
        for (uint32_t d = 0; d < num_disks_; ++d) {
            if (orig[d].empty()) continue;
            std::vector<int64_t> sub_lbas(orig[d].size(), -1);
            out_epochs[d] = disks_[d]->alloc_put_batch(sub_h[d].data(), sub_nb[d].data(), sub_h[d].size(), sub_lbas.data());
            for (size_t k = 0; k < orig[d].size(); ++k) {
                size_t idx = orig[d][k];
                out_disks[idx] = static_cast<uint8_t>(d);
                out_lbas[idx] = sub_lbas[k];
            }
        }
    }

    void commit_put_batch(const KeyHash128* hashes, const uint8_t* ok_flags, size_t n,
                          const uint32_t epochs[kMaxDisks]) {
        if (n == 0) return;
        if (num_disks_ == 1u) {
            disks_[0]->commit_put_batch(hashes, ok_flags, n, epochs[0]);
            return;
        }
        std::vector<KeyHash128> sub_h[kMaxDisks];
        std::vector<uint8_t> sub_ok[kMaxDisks];
        for (size_t i = 0; i < n; ++i) {
            uint32_t d = select_disk_for_hash(hashes[i], num_disks_);
            sub_h[d].push_back(hashes[i]);
            sub_ok[d].push_back(ok_flags[i]);
        }
        for (uint32_t d = 0; d < num_disks_; ++d) {
            if (!sub_h[d].empty()) {
                disks_[d]->commit_put_batch(sub_h[d].data(), sub_ok[d].data(), sub_h[d].size(), epochs[d]);
            }
        }
    }

private:
    std::string shm_name_;
    uint32_t num_disks_ = 1;
    std::vector<std::unique_ptr<ShmMetaClient>> disks_;
};

} // namespace mflashkv_shm

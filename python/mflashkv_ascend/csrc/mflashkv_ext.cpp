#include "mflashkv/ascend.hpp"
#include "shm_meta.hpp"

#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr size_t kPageBytes = 4096;
constexpr size_t kMaxPagesPerChunk = 65536; // 256 MiB per kernel wave chunk
constexpr size_t kDefaultStagingMb = 128;
constexpr uint32_t kDefaultMaxPolls = 10000000;
constexpr uint64_t kPollTimeoutUs = 60000000ULL;
constexpr double kTargetFill = 0.85;
constexpr uint64_t kMinEpochNs = 2200000ULL;
constexpr uint64_t kMaxEpochNs = 3800000ULL;
constexpr uint64_t kEpochStepNs = 200000ULL;
constexpr uint64_t kEpochDeadbandNs = 350000ULL;
constexpr uint64_t kEpochUpdateMinIntervalNs = 100000000ULL;
constexpr uint32_t kMinSleepUs = 250;
constexpr uint32_t kMaxSleepUs = 5000;
constexpr size_t kNvmeQueueDepth = 256;

std::string auto_detect_npu_eid(unsigned phy_dev, const std::string& pattern) {
    char out[64]{};
    int rc = mflashkv::ascend::find_npu_eid(phy_dev, pattern.c_str(), out, sizeof(out));
    if (rc != 0) {
        throw std::runtime_error("find_npu_eid failed for device " + std::to_string(phy_dev) +
                                 " pattern='" + pattern + "' rc=" + std::to_string(rc));
    }
    return std::string(out);
}

void wait_monotonic_abs(uint64_t target_ns) {
    struct timespec ts{};
    ts.tv_sec = static_cast<time_t>(target_ns / 1000000000ULL);
    ts.tv_nsec = static_cast<long>(target_ns % 1000000000ULL);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}

void wait_monotonic_rel_us(uint32_t us) {
    if (us == 0) return;
    wait_monotonic_abs(mflashkv_shm::monotonic_ns() + static_cast<uint64_t>(us) * 1000ULL);
}

struct ReadPinGuard {
    mflashkv_shm::MultiDiskShmMetaClient* meta = nullptr;
    const mflashkv_shm::KeyHash128* hashes = nullptr;
    size_t count = 0;

    ~ReadPinGuard() {
        if (meta && hashes && count > 0) {
            meta->release_get_batch(hashes, count);
        }
    }
};

struct LinkPool {
    std::mutex mu;
    int device_id = 0;
    int physical_device = 0;
    aclrtStream stream = nullptr;
    std::unique_ptr<mflashkv::ascend::IoLink[]> links;
    size_t num_links = 0;
    uint32_t num_disks = 0;
    std::vector<size_t> disk_link_offset;
    void* links_mem = nullptr;

    mflashkv::IoBatch* dev_batches[2] = {nullptr, nullptr};
    mflashkv::IoRequest* dev_reqs[2] = {nullptr, nullptr};
    uint32_t* dev_counts[2] = {nullptr, nullptr};
    mflashkv::IoBatch* h_batches[2] = {nullptr, nullptr};
    mflashkv::IoRequest* h_reqs[2] = {nullptr, nullptr};
    uint32_t* h_counts[2] = {nullptr, nullptr};
    mflashkv::IoStatus* dev_stats = nullptr;
    mflashkv::ascend::LinkProgress* dev_progress = nullptr;
    mflashkv::ascend::LinkProgress* h_progress = nullptr;
    uint8_t* dev_staging = nullptr;
    size_t staging_bytes = 0;
    uint32_t buf_idx = 0;
    double ewma_us_per_page = 15.5;

    void init(int dev_id, int phy_dev, const std::string& cpu_dev, const std::string& npu_eid,
              const std::vector<std::vector<std::string>>& disk_ep_paths, bool disable_fua) {
        device_id = dev_id;
        physical_device = phy_dev;
        if (disk_ep_paths.empty() || disk_ep_paths.size() > mflashkv_shm::kMaxDisks) {
            throw std::runtime_error("LinkPool requires 1.." + std::to_string(mflashkv_shm::kMaxDisks) + " disks");
        }
        num_disks = static_cast<uint32_t>(disk_ep_paths.size());
        disk_link_offset.clear();
        disk_link_offset.reserve(num_disks + 1);
        disk_link_offset.push_back(0);

        std::vector<std::string> flat_paths;
        for (uint32_t d = 0; d < num_disks; ++d) {
            if (disk_ep_paths[d].empty()) {
                throw std::runtime_error("LinkPool disk " + std::to_string(d) + " requires at least one endpoint file");
            }
            for (const auto& p : disk_ep_paths[d]) flat_paths.push_back(p);
            disk_link_offset.push_back(flat_paths.size());
        }

        if (aclrtSetDevice(dev_id) != ACL_SUCCESS) {
            throw std::runtime_error("aclrtSetDevice failed for dev " + std::to_string(dev_id));
        }
        if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
            throw std::runtime_error("aclrtCreateStream failed");
        }
        const size_t n = flat_paths.size();
        const size_t link_sz = (mflashkv::ascend::link_storage_bytes() + 4095) & ~size_t(4095);
        if (aclrtMalloc(&links_mem, link_sz * n, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            throw std::runtime_error("aclrtMalloc links_mem failed");
        }
        links.reset(new mflashkv::ascend::IoLink[n]{});
        num_links = n;
        for (size_t i = 0; i < n; ++i) {
            mflashkv_urma_endpoint wire{};
            std::ifstream f(flat_paths[i], std::ios::binary);
            if (!f.read(reinterpret_cast<char*>(&wire), sizeof(wire))) {
                throw std::runtime_error("Failed to read URMA endpoint file: " + flat_paths[i]);
            }
            mflashkv::ascend::LinkOptions opt{};
            opt.cpu_device = cpu_dev.c_str();
            opt.physical_device = static_cast<unsigned>(phy_dev);
            opt.source_eid = npu_eid.c_str();
            opt.max_polls = kDefaultMaxPolls;
            opt.disable_fua = disable_fua;
            int rc = mflashkv::ascend::open_link(
                opt, wire, static_cast<uint8_t*>(links_mem) + i * link_sz, &links[i]);
            if (rc != 0) {
                throw std::runtime_error("open_link failed for " + flat_paths[i] + " rc=" + std::to_string(rc));
            }
        }
        staging_bytes = kDefaultStagingMb * 1024ULL * 1024ULL;
        for (int bi = 0; bi < 2; ++bi) {
            if (aclrtMalloc(reinterpret_cast<void**>(&dev_batches[bi]), sizeof(mflashkv::IoBatch) * n,
                            ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
                aclrtMalloc(reinterpret_cast<void**>(&dev_reqs[bi]), sizeof(mflashkv::IoRequest) * kMaxPagesPerChunk,
                            ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
                aclrtMalloc(reinterpret_cast<void**>(&dev_counts[bi]), sizeof(uint32_t) * n,
                            ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
                aclrtMallocHost(reinterpret_cast<void**>(&h_batches[bi]), sizeof(mflashkv::IoBatch) * n) != ACL_SUCCESS ||
                aclrtMallocHost(reinterpret_cast<void**>(&h_reqs[bi]), sizeof(mflashkv::IoRequest) * kMaxPagesPerChunk) != ACL_SUCCESS ||
                aclrtMallocHost(reinterpret_cast<void**>(&h_counts[bi]), sizeof(uint32_t) * n) != ACL_SUCCESS) {
                throw std::runtime_error("LinkPool double-buffer allocation failed");
            }
        }
        if (aclrtMalloc(reinterpret_cast<void**>(&dev_stats), sizeof(mflashkv::IoStatus) * kMaxPagesPerChunk,
                        ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(reinterpret_cast<void**>(&dev_progress), sizeof(mflashkv::ascend::LinkProgress) * n,
                        ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMallocHost(reinterpret_cast<void**>(&h_progress), sizeof(mflashkv::ascend::LinkProgress) * n) != ACL_SUCCESS ||
            aclrtMalloc(reinterpret_cast<void**>(&dev_staging), staging_bytes,
                        ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            throw std::runtime_error("LinkPool progress/staging allocation failed");
        }
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu);
        if (stream) {
            aclrtSetDevice(device_id);
            aclrtSynchronizeStream(stream);
        }
        for (size_t i = 0; i < num_links; ++i) {
            if (links[i].connection) (void)mflashkv::ascend::close_link(&links[i]);
        }
        links.reset();
        num_links = 0;
        num_disks = 0;
        disk_link_offset.clear();
        if (dev_staging) { aclrtFree(dev_staging); dev_staging = nullptr; }
        if (dev_progress) { aclrtFree(dev_progress); dev_progress = nullptr; }
        if (h_progress) { aclrtFreeHost(h_progress); h_progress = nullptr; }
        if (dev_stats) { aclrtFree(dev_stats); dev_stats = nullptr; }
        for (int bi = 0; bi < 2; ++bi) {
            if (dev_counts[bi]) { aclrtFree(dev_counts[bi]); dev_counts[bi] = nullptr; }
            if (dev_reqs[bi]) { aclrtFree(dev_reqs[bi]); dev_reqs[bi] = nullptr; }
            if (dev_batches[bi]) { aclrtFree(dev_batches[bi]); dev_batches[bi] = nullptr; }
            if (h_counts[bi]) { aclrtFreeHost(h_counts[bi]); h_counts[bi] = nullptr; }
            if (h_reqs[bi]) { aclrtFreeHost(h_reqs[bi]); h_reqs[bi] = nullptr; }
            if (h_batches[bi]) { aclrtFreeHost(h_batches[bi]); h_batches[bi] = nullptr; }
        }
        if (links_mem) { aclrtFree(links_mem); links_mem = nullptr; }
        if (stream) { aclrtDestroyStream(stream); stream = nullptr; }
    }

    ~LinkPool() { close(); }
};

struct CopyOp {
    uint64_t user_ptr;
    size_t staging_off;
    size_t len;
};

struct PagePlan {
    uint64_t lba;
    uint64_t hbm_addr;
    size_t key_idx;
    uint8_t disk_id;
};

uint32_t calc_num_blocks_slice(const uint64_t* sizes, size_t n) {
    uint64_t aligned_blocks = 0;
    uint64_t small_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t sz = sizes[i];
        if (sz == 0) continue;
        if ((sz & (kPageBytes - 1)) == 0) aligned_blocks += sz / kPageBytes;
        else small_bytes += sz;
    }
    return static_cast<uint32_t>(aligned_blocks + (small_bytes + kPageBytes - 1) / kPageBytes);
}

void flatten_nested_u64(const py::sequence& keys_seq,
                        const py::sequence& addrs_seq,
                        const py::sequence& sizes_seq,
                        std::vector<mflashkv_shm::KeyHash128>& hashes,
                        std::vector<uint32_t>& offsets,
                        std::vector<uint64_t>& flat_addrs,
                        std::vector<uint64_t>& flat_sizes) {
    const size_t nkeys = py::len(keys_seq);
    if (py::len(addrs_seq) != nkeys || py::len(sizes_seq) != nkeys) {
        throw std::invalid_argument("Mismatched keys/addrs/sizes lengths");
    }
    hashes.resize(nkeys);
    offsets.resize(nkeys + 1);
    offsets[0] = 0;
    for (size_t i = 0; i < nkeys; ++i) {
        std::string ks = py::cast<std::string>(keys_seq[i]);
        hashes[i] = mflashkv_shm::hash_key128(ks.data(), ks.size());
        py::sequence ka = py::cast<py::sequence>(addrs_seq[i]);
        py::sequence kz = py::cast<py::sequence>(sizes_seq[i]);
        const size_t ns = py::len(ka);
        if (py::len(kz) != ns) throw std::invalid_argument("Mismatched addr/size slice lengths");
        for (size_t j = 0; j < ns; ++j) {
            flat_addrs.push_back(py::cast<uint64_t>(ka[j]));
            flat_sizes.push_back(py::cast<uint64_t>(kz[j]));
        }
        offsets[i + 1] = static_cast<uint32_t>(flat_addrs.size());
    }
}

} // namespace

class PyShmMetaClient {
public:
    PyShmMetaClient(const std::string& shm_name = "/mflashkv_meta",
                    uint64_t max_blocks = mflashkv_shm::kDefaultMaxBlocks,
                    bool reset = false,
                    uint32_t num_disks = 1)
        : client_(shm_name, max_blocks, num_disks, reset) {}

    mflashkv_shm::MultiDiskShmMetaClient& native() { return client_; }
    uint32_t num_disks() const { return client_.num_disks(); }

    py::list exists(const py::sequence& keys_seq) {
        const size_t n = py::len(keys_seq);
        std::vector<mflashkv_shm::KeyHash128> hashes(n);
        for (size_t i = 0; i < n; ++i) {
            std::string ks = py::cast<std::string>(keys_seq[i]);
            hashes[i] = mflashkv_shm::hash_key128(ks.data(), ks.size());
        }
        std::vector<int> out(n, 0);
        {
            py::gil_scoped_release release;
            client_.exists_batch(hashes.data(), n, out.data());
        }
        py::list res(n);
        for (size_t i = 0; i < n; ++i) res[i] = out[i];
        return res;
    }

    void clear() {
        py::gil_scoped_release release;
        client_.clear();
    }

    void reset_stats() { client_.reset_stats(); }

    py::dict get_stats() const {
        py::dict d;
        d["shm_name"] = client_.shm_name();
        d["num_disks"] = client_.num_disks();
        uint64_t committed_keys = 0, committed_blocks = 0, pinned = 0;
        uint64_t evict_skipped = 0, evicted = 0, recovered = 0;
        uint64_t get_hits = 0, get_misses = 0, put_commits = 0, put_aborts = 0;
        uint64_t poll_epoch_us = 0;
        py::list per_disk;
        for (uint32_t idx = 0; idx < client_.num_disks(); ++idx) {
            const auto* r = client_.disk(idx).region();
            if (!r) continue;
            committed_keys += r->committed_keys;
            committed_blocks += r->committed_blocks;
            pinned += r->pinned_readers_total.load();
            evict_skipped += r->evict_skipped_pinned.load();
            evicted += r->evicted_keys.load();
            recovered += r->recovered_dead_locks.load();
            get_hits += r->get_hits.load();
            get_misses += r->get_misses.load();
            put_commits += r->put_commits.load();
            put_aborts += r->put_aborts.load();
            if (idx == 0) poll_epoch_us = r->poll_ctrl.epoch_ns.load() / 1000ULL;
            py::dict dd;
            dd["disk"] = idx;
            dd["shm_name"] = client_.disk(idx).shm_name();
            dd["committed_keys"] = r->committed_keys;
            dd["committed_blocks"] = r->committed_blocks;
            dd["get_hits"] = r->get_hits.load();
            dd["put_commits"] = r->put_commits.load();
            dd["evicted_keys"] = r->evicted_keys.load();
            per_disk.append(dd);
        }
        d["committed_keys"] = committed_keys;
        d["committed_blocks"] = committed_blocks;
        d["pinned_readers_total"] = pinned;
        d["evict_skipped_pinned"] = evict_skipped;
        d["evicted_keys"] = evicted;
        d["recovered_dead_locks"] = recovered;
        d["get_hits"] = get_hits;
        d["get_misses"] = get_misses;
        d["put_commits"] = put_commits;
        d["put_aborts"] = put_aborts;
        d["poll_epoch_us"] = poll_epoch_us;
        d["per_disk"] = per_disk;
        return d;
    }

    void close() { client_.close(); }

private:
    mflashkv_shm::MultiDiskShmMetaClient client_;
};

class MFlashKVEngine {
public:
    // Single-disk constructor (100% compatible with PR-0c / PR-1).
    MFlashKVEngine(int device_id,
                   const std::string& cpu_device,
                   const std::string& npu_eid,
                   const std::vector<std::string>& read_ep_paths,
                   const std::vector<std::string>& write_ep_paths,
                   int physical_device = -1,
                   int qos_priority = 0,
                   bool disable_fua = true)
        : MFlashKVEngine(device_id, cpu_device, npu_eid,
                         std::vector<std::vector<std::string>>{read_ep_paths},
                         std::vector<std::vector<std::string>>{write_ep_paths},
                         physical_device, qos_priority, disable_fua) {}

    // Multi-disk constructor: per-disk read/write URMA endpoint lists.
    MFlashKVEngine(int device_id,
                   const std::string& cpu_device,
                   const std::string& npu_eid,
                   const std::vector<std::vector<std::string>>& disk_read_ep_paths,
                   const std::vector<std::vector<std::string>>& disk_write_ep_paths,
                   int physical_device = -1,
                   int qos_priority = 0,
                   bool disable_fua = true)
        : device_id_(device_id),
          physical_device_(physical_device >= 0 ? physical_device : device_id),
          qos_priority_(qos_priority),
          disable_fua_(disable_fua),
          cpu_device_(cpu_device),
          npu_eid_(npu_eid) {
        if (npu_eid_.empty()) {
            throw std::invalid_argument("MFlashKVEngine requires an explicit npu_eid");
        }
        if (disk_read_ep_paths.size() != disk_write_ep_paths.size()) {
            throw std::invalid_argument("disk_read_ep_paths and disk_write_ep_paths must have equal disk counts");
        }
        if (aclrtSetDevice(device_id_) != ACL_SUCCESS) {
            throw std::runtime_error("aclrtSetDevice failed for device " + std::to_string(device_id_));
        }
        read_pool_.init(device_id_, physical_device_, cpu_device_, npu_eid_, disk_read_ep_paths, disable_fua_);
        write_pool_.init(device_id_, physical_device_, cpu_device_, npu_eid_, disk_write_ep_paths, disable_fua_);
        num_disks_ = read_pool_.num_disks;
        small_write_fast_pages_ = write_pool_.num_links * kNvmeQueueDepth;
    }

    static uint64_t calc_num_blocks(const std::vector<uint64_t>& sizes) {
        return calc_num_blocks_slice(sizes.data(), sizes.size());
    }

    void attach_shm(PyShmMetaClient& meta) {
        if (meta.num_disks() != num_disks_) {
            throw std::invalid_argument("ShmMetaClient num_disks (" + std::to_string(meta.num_disks()) +
                                        ") does not match MFlashKVEngine num_disks (" + std::to_string(num_disks_) + ")");
        }
        shm_region_ = meta.native().primary_region();
        worker_shm_ = meta.native().disk(0).register_worker(
            device_id_, device_id_, physical_device_,
            read_pool_.num_links, write_pool_.num_links, npu_eid_);
    }

    py::list meta_get(PyShmMetaClient& meta,
                      const py::sequence& keys_seq,
                      const py::sequence& addrs_seq,
                      const py::sequence& sizes_seq) {
        if (meta.num_disks() != num_disks_) {
            throw std::invalid_argument("ShmMetaClient num_disks mismatch in meta_get");
        }
        const size_t nkeys = py::len(keys_seq);
        if (nkeys == 0) return py::list();

        std::vector<mflashkv_shm::KeyHash128> hashes;
        std::vector<uint32_t> offsets;
        std::vector<uint64_t> flat_addrs, flat_sizes;
        flatten_nested_u64(keys_seq, addrs_seq, sizes_seq, hashes, offsets, flat_addrs, flat_sizes);

        std::vector<uint8_t> results(nkeys, 0);
        {
            py::gil_scoped_release release;
            std::vector<uint8_t> disks(nkeys, 0);
            std::vector<int64_t> lbas(nkeys, -1);
            std::vector<uint32_t> nblocks(nkeys, 0);
            meta.native().lookup_get_batch(hashes.data(), nkeys, disks.data(), lbas.data(), nblocks.data());

            std::vector<size_t> hit_orig;
            std::vector<mflashkv_shm::KeyHash128> hit_hashes;
            std::vector<uint8_t> hit_disks;
            std::vector<uint64_t> hit_lbas;
            std::vector<uint32_t> hit_offsets;
            std::vector<uint64_t> hit_addrs, hit_sizes;
            hit_orig.reserve(nkeys);
            hit_hashes.reserve(nkeys);
            hit_disks.reserve(nkeys);
            hit_lbas.reserve(nkeys);
            hit_offsets.reserve(nkeys + 1);
            for (size_t i = 0; i < nkeys; ++i) {
                if (lbas[i] >= 0) {
                    hit_orig.push_back(i);
                    hit_hashes.push_back(hashes[i]);
                    hit_disks.push_back(disks[i]);
                    hit_lbas.push_back(static_cast<uint64_t>(lbas[i]));
                    hit_offsets.push_back(static_cast<uint32_t>(hit_addrs.size()));
                    for (uint32_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        hit_addrs.push_back(flat_addrs[j]);
                        hit_sizes.push_back(flat_sizes[j]);
                    }
                }
            }
            hit_offsets.push_back(static_cast<uint32_t>(hit_addrs.size()));

            ReadPinGuard pin_guard{&meta.native(), hit_hashes.data(), hit_hashes.size()};
            if (!hit_orig.empty()) {
                std::vector<uint8_t> hit_ok(hit_orig.size(), 1);
                execute_flat(read_pool_, mflashkv::Operation::Read,
                             hit_disks.data(), hit_lbas.data(), hit_offsets.data(),
                             hit_addrs.data(), hit_sizes.data(), hit_orig.size(), hit_ok.data());
                for (size_t k = 0; k < hit_orig.size(); ++k) results[hit_orig[k]] = hit_ok[k];
            }
        }
        py::list res(nkeys);
        for (size_t i = 0; i < nkeys; ++i) res[i] = py::bool_(results[i] != 0);
        return res;
    }

    py::list meta_put(PyShmMetaClient& meta,
                      const py::sequence& keys_seq,
                      const py::sequence& addrs_seq,
                      const py::sequence& sizes_seq) {
        if (meta.num_disks() != num_disks_) {
            throw std::invalid_argument("ShmMetaClient num_disks mismatch in meta_put");
        }
        const size_t nkeys = py::len(keys_seq);
        if (nkeys == 0) return py::list();

        std::vector<mflashkv_shm::KeyHash128> hashes;
        std::vector<uint32_t> offsets;
        std::vector<uint64_t> flat_addrs, flat_sizes;
        flatten_nested_u64(keys_seq, addrs_seq, sizes_seq, hashes, offsets, flat_addrs, flat_sizes);

        std::vector<uint8_t> results(nkeys, 1);
        {
            py::gil_scoped_release release;
            std::vector<uint32_t> nblocks(nkeys, 0);
            for (size_t i = 0; i < nkeys; ++i) {
                nblocks[i] = calc_num_blocks_slice(flat_sizes.data() + offsets[i], offsets[i + 1] - offsets[i]);
            }
            std::vector<uint8_t> disks(nkeys, 0);
            std::vector<int64_t> lbas(nkeys, -1);
            uint32_t alloc_epochs[mflashkv_shm::kMaxDisks]{};
            meta.native().alloc_put_batch(hashes.data(), nblocks.data(), nkeys,
                                          disks.data(), lbas.data(), alloc_epochs);

            std::vector<size_t> act_orig;
            std::vector<mflashkv_shm::KeyHash128> act_hashes;
            std::vector<uint8_t> act_disks;
            std::vector<uint64_t> act_lbas;
            std::vector<uint32_t> act_offsets;
            std::vector<uint64_t> act_addrs, act_sizes;
            act_orig.reserve(nkeys);
            act_hashes.reserve(nkeys);
            act_disks.reserve(nkeys);
            act_lbas.reserve(nkeys);
            act_offsets.reserve(nkeys + 1);
            for (size_t i = 0; i < nkeys; ++i) {
                if (lbas[i] >= 0) {
                    act_orig.push_back(i);
                    act_hashes.push_back(hashes[i]);
                    act_disks.push_back(disks[i]);
                    act_lbas.push_back(static_cast<uint64_t>(lbas[i]));
                    act_offsets.push_back(static_cast<uint32_t>(act_addrs.size()));
                    for (uint32_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        act_addrs.push_back(flat_addrs[j]);
                        act_sizes.push_back(flat_sizes[j]);
                    }
                } else if (lbas[i] == -2) {
                    results[i] = 0;
                }
            }
            act_offsets.push_back(static_cast<uint32_t>(act_addrs.size()));

            if (!act_orig.empty()) {
                std::vector<uint8_t> act_ok(act_orig.size(), 1);
                execute_flat(write_pool_, mflashkv::Operation::Write,
                             act_disks.data(), act_lbas.data(), act_offsets.data(),
                             act_addrs.data(), act_sizes.data(), act_orig.size(), act_ok.data());
                meta.native().commit_put_batch(act_hashes.data(), act_ok.data(), act_orig.size(), alloc_epochs);
                for (size_t k = 0; k < act_orig.size(); ++k) results[act_orig[k]] = act_ok[k];
            }
        }
        py::list res(nkeys);
        for (size_t i = 0; i < nkeys; ++i) res[i] = py::bool_(results[i] != 0);
        return res;
    }

    py::dict get_stats() const {
        py::dict d;
        d["device_id"] = device_id_;
        d["physical_device"] = physical_device_;
        d["qos_priority"] = qos_priority_;
        d["disable_fua"] = disable_fua_;
        d["num_disks"] = num_disks_;
        d["npu_eid"] = npu_eid_;
        d["read_links"] = read_pool_.num_links;
        d["write_links"] = write_pool_.num_links;
        d["get_calls"] = get_calls_.load();
        d["get_bytes"] = get_bytes_.load();
        d["get_pages"] = get_pages_.load();
        d["get_zc_pages"] = get_zc_pages_.load();
        d["put_calls"] = put_calls_.load();
        d["put_bytes"] = put_bytes_.load();
        d["put_pages"] = put_pages_.load();
        d["put_zc_pages"] = put_zc_pages_.load();
        d["io_errors"] = io_errors_.load();
        return d;
    }

    void close() {
        py::gil_scoped_release release;
        worker_shm_ = nullptr;
        shm_region_ = nullptr;
        read_pool_.close();
        write_pool_.close();
    }

private:
    void execute_flat(LinkPool& pool,
                      mflashkv::Operation op,
                      const uint8_t* disk_ids,
                      const uint64_t* lba_starts,
                      const uint32_t* key_offsets,
                      const uint64_t* flat_addrs,
                      const uint64_t* flat_sizes,
                      size_t nkeys,
                      uint8_t* ok_out) {
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.num_links == 0) {
            std::memset(ok_out, 0, nkeys);
            return;
        }
        aclrtSetDevice(pool.device_id);
        const auto t_start = std::chrono::steady_clock::now();

        size_t key_cursor = 0;
        uint64_t batch_bytes = 0, batch_pages = 0, batch_zc_pages = 0;
        std::vector<PagePlan> pages;
        std::vector<CopyOp> copies;
        pages.reserve(4096);
        copies.reserve(256);

        while (key_cursor < nkeys) {
            pages.clear();
            copies.clear();
            size_t staging_used = 0, chunk_keys = 0;

            while (key_cursor < nkeys) {
                const uint32_t s_beg = key_offsets[key_cursor];
                const uint32_t s_end = key_offsets[key_cursor + 1];
                const uint8_t d_id = disk_ids[key_cursor];
                if (d_id >= pool.num_disks) {
                    ok_out[key_cursor] = 0;
                    record_error();
                    key_cursor++;
                    continue;
                }
                size_t k_pages = 0, k_staging = 0;
                uint64_t k_small_bytes = 0, k_total_bytes = 0;
                for (uint32_t s = s_beg; s < s_end; ++s) {
                    uint64_t sz = flat_sizes[s], ptr = flat_addrs[s];
                    if (sz == 0) continue;
                    k_total_bytes += sz;
                    if ((sz & (kPageBytes - 1)) == 0) {
                        k_pages += sz / kPageBytes;
                        if ((ptr & (kPageBytes - 1)) != 0) k_staging += sz;
                    } else {
                        k_small_bytes += sz;
                    }
                }
                if (k_small_bytes > 0) {
                    size_t packed_pages = (k_small_bytes + kPageBytes - 1) / kPageBytes;
                    k_pages += packed_pages;
                    k_staging += packed_pages * kPageBytes;
                }
                if (k_pages == 0) { key_cursor++; continue; }
                if (k_pages > kMaxPagesPerChunk || k_staging > pool.staging_bytes) {
                    ok_out[key_cursor] = 0;
                    record_error();
                    key_cursor++;
                    continue;
                }
                if (chunk_keys > 0 &&
                    (pages.size() + k_pages > kMaxPagesPerChunk || staging_used + k_staging > pool.staging_bytes)) {
                    break;
                }

                uint64_t cur_lba = lba_starts[key_cursor];
                size_t k_zc = 0;
                for (uint32_t s = s_beg; s < s_end; ++s) {
                    uint64_t sz = flat_sizes[s], ptr = flat_addrs[s];
                    if (sz == 0 || (sz & (kPageBytes - 1)) != 0) continue;
                    size_t np = sz / kPageBytes;
                    if ((ptr & (kPageBytes - 1)) == 0) {
                        for (size_t p = 0; p < np; ++p) {
                            pages.push_back({cur_lba + p, ptr + p * kPageBytes, key_cursor, d_id});
                        }
                        k_zc += np;
                    } else {
                        size_t st_off = staging_used;
                        copies.push_back({ptr, st_off, sz});
                        uint64_t st_addr = reinterpret_cast<uint64_t>(pool.dev_staging + st_off);
                        for (size_t p = 0; p < np; ++p) {
                            pages.push_back({cur_lba + p, st_addr + p * kPageBytes, key_cursor, d_id});
                        }
                        staging_used += sz;
                    }
                    cur_lba += np;
                }
                if (k_small_bytes > 0) {
                    size_t st_base = staging_used;
                    size_t packed_pages = (k_small_bytes + kPageBytes - 1) / kPageBytes;
                    size_t cur_off = st_base;
                    for (uint32_t s = s_beg; s < s_end; ++s) {
                        uint64_t sz = flat_sizes[s], ptr = flat_addrs[s];
                        if (sz == 0 || (sz & (kPageBytes - 1)) == 0) continue;
                        copies.push_back({ptr, cur_off, sz});
                        cur_off += sz;
                    }
                    uint64_t st_addr = reinterpret_cast<uint64_t>(pool.dev_staging + st_base);
                    for (size_t p = 0; p < packed_pages; ++p) {
                        pages.push_back({cur_lba + p, st_addr + p * kPageBytes, key_cursor, d_id});
                    }
                    staging_used += packed_pages * kPageBytes;
                }
                batch_bytes += k_total_bytes;
                batch_pages += k_pages;
                batch_zc_pages += k_zc;
                chunk_keys++;
                key_cursor++;
            }

            if (!pages.empty() && !run_chunk(pool, op, pages, copies, ok_out)) {
                record_error();
            }
        }

        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_start).count());
        if (op == mflashkv::Operation::Read) {
            get_calls_.fetch_add(1, std::memory_order_relaxed);
            get_bytes_.fetch_add(batch_bytes, std::memory_order_relaxed);
            get_pages_.fetch_add(batch_pages, std::memory_order_relaxed);
            get_zc_pages_.fetch_add(batch_zc_pages, std::memory_order_relaxed);
            if (worker_shm_) {
                worker_shm_->get_calls.fetch_add(1, std::memory_order_relaxed);
                worker_shm_->get_keys.fetch_add(nkeys, std::memory_order_relaxed);
                worker_shm_->get_bytes.fetch_add(batch_bytes, std::memory_order_relaxed);
                worker_shm_->get_pages.fetch_add(batch_pages, std::memory_order_relaxed);
                worker_shm_->get_zc_pages.fetch_add(batch_zc_pages, std::memory_order_relaxed);
                worker_shm_->get_us.fetch_add(us, std::memory_order_relaxed);
            }
        } else {
            put_calls_.fetch_add(1, std::memory_order_relaxed);
            put_bytes_.fetch_add(batch_bytes, std::memory_order_relaxed);
            put_pages_.fetch_add(batch_pages, std::memory_order_relaxed);
            put_zc_pages_.fetch_add(batch_zc_pages, std::memory_order_relaxed);
            if (worker_shm_) {
                worker_shm_->put_calls.fetch_add(1, std::memory_order_relaxed);
                worker_shm_->put_keys.fetch_add(nkeys, std::memory_order_relaxed);
                worker_shm_->put_bytes.fetch_add(batch_bytes, std::memory_order_relaxed);
                worker_shm_->put_pages.fetch_add(batch_pages, std::memory_order_relaxed);
                worker_shm_->put_zc_pages.fetch_add(batch_zc_pages, std::memory_order_relaxed);
                worker_shm_->put_us.fetch_add(us, std::memory_order_relaxed);
            }
        }
    }

    void maybe_update_shared_epoch(double ewma_us_per_page) {
        if (!shm_region_) return;
        uint64_t now_ns = mflashkv_shm::monotonic_ns();
        uint64_t prev_ts = shm_region_->poll_ctrl.last_update_ns.load(std::memory_order_relaxed);
        if (now_ns - prev_ts < kEpochUpdateMinIntervalNs) return;
        double desired_us = std::clamp(255.0 * kTargetFill * ewma_us_per_page,
                                       double(kMinEpochNs / 1000ULL), double(kMaxEpochNs / 1000ULL));
        uint64_t desired_ns = static_cast<uint64_t>(desired_us) * 1000ULL;
        desired_ns = ((desired_ns + kEpochStepNs / 2) / kEpochStepNs) * kEpochStepNs;
        desired_ns = std::clamp(desired_ns, kMinEpochNs, kMaxEpochNs);
        uint64_t cur_ns = shm_region_->poll_ctrl.epoch_ns.load(std::memory_order_relaxed);
        uint64_t diff = (desired_ns > cur_ns) ? (desired_ns - cur_ns) : (cur_ns - desired_ns);
        if (diff >= kEpochDeadbandNs &&
            shm_region_->poll_ctrl.last_update_ns.compare_exchange_strong(prev_ts, now_ns)) {
            shm_region_->poll_ctrl.epoch_ns.store(desired_ns, std::memory_order_relaxed);
            shm_region_->poll_ctrl.epoch_updates.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool run_chunk(LinkPool& pool,
                   mflashkv::Operation op,
                   const std::vector<PagePlan>& pages,
                   const std::vector<CopyOp>& copies,
                   uint8_t* ok_out) {
        const size_t total_pages = pages.size();
        const uint32_t bi = pool.buf_idx;
        pool.buf_idx ^= 1u;

        if (op == mflashkv::Operation::Write && !copies.empty()) {
            for (const auto& c : copies) {
                if (aclrtMemcpyAsync(pool.dev_staging + c.staging_off, c.len,
                                     reinterpret_cast<const void*>(c.user_ptr), c.len,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, pool.stream) != ACL_SUCCESS) {
                    for (const auto& p : pages) ok_out[p.key_idx] = 0;
                    return false;
                }
            }
        }

        // Partition pages by owning disk so all active NVMe drives execute concurrently
        // inside one submit_batches / poll_batches AIV kernel launch.
        std::vector<size_t> disk_page_idx[mflashkv_shm::kMaxDisks];
        for (size_t idx = 0; idx < total_pages; ++idx) {
            disk_page_idx[pages[idx].disk_id].push_back(idx);
        }

        auto* h_batches = pool.h_batches[bi];
        auto* h_counts = pool.h_counts[bi];
        auto* h_reqs = pool.h_reqs[bi];
        std::vector<size_t> req_key_idx(total_pages);

        size_t active_links = 0;
        size_t off = 0;
        uint32_t max_link_cnt = 0;
        for (uint32_t d = 0; d < pool.num_disks; ++d) {
            const auto& dp = disk_page_idx[d];
            if (dp.empty()) continue;
            const size_t link_beg = pool.disk_link_offset[d];
            const size_t link_cnt = pool.disk_link_offset[d + 1] - link_beg;
            const size_t d_active = std::min(link_cnt, dp.size());
            const size_t base = dp.size() / d_active;
            const size_t rem = dp.size() % d_active;
            size_t dp_pos = 0;
            for (size_t i = 0; i < d_active; ++i) {
                const size_t cnt = base + (i < rem ? 1 : 0);
                if (cnt > max_link_cnt) max_link_cnt = static_cast<uint32_t>(cnt);
                h_counts[active_links] = static_cast<uint32_t>(cnt);
                h_batches[active_links] = {
                    pool.links[link_beg + i].device,
                    {pool.dev_reqs[bi] + off, pool.dev_counts[bi] + active_links, static_cast<uint32_t>(cnt)},
                    pool.dev_stats + off
                };
                for (size_t j = 0; j < cnt; ++j) {
                    const auto& pg = pages[dp[dp_pos + j]];
                    h_reqs[off + j] = {pg.lba, reinterpret_cast<uint8_t*>(pg.hbm_addr), 0};
                    req_key_idx[off + j] = pg.key_idx;
                }
                dp_pos += cnt;
                off += cnt;
                active_links++;
            }
        }

        if (active_links == 0) return true;

        if (aclrtMemcpyAsync(pool.dev_batches[bi], sizeof(mflashkv::IoBatch) * active_links,
                             h_batches, sizeof(mflashkv::IoBatch) * active_links,
                             ACL_MEMCPY_HOST_TO_DEVICE, pool.stream) != ACL_SUCCESS ||
            aclrtMemcpyAsync(pool.dev_counts[bi], sizeof(uint32_t) * active_links,
                             h_counts, sizeof(uint32_t) * active_links,
                             ACL_MEMCPY_HOST_TO_DEVICE, pool.stream) != ACL_SUCCESS ||
            aclrtMemcpyAsync(pool.dev_reqs[bi], sizeof(mflashkv::IoRequest) * total_pages,
                             h_reqs, sizeof(mflashkv::IoRequest) * total_pages,
                             ACL_MEMCPY_HOST_TO_DEVICE, pool.stream) != ACL_SUCCESS) {
            for (const auto& p : pages) ok_out[p.key_idx] = 0;
            return false;
        }

        if (mflashkv::ascend::submit_batches(
                pool.dev_batches[bi], static_cast<uint32_t>(active_links), pool.stream, op) != 0 ||
            aclrtSynchronizeStream(pool.stream) != ACL_SUCCESS) {
            for (const auto& p : pages) ok_out[p.key_idx] = 0;
            return false;
        }

        const bool small_fast_write = (op == mflashkv::Operation::Write && total_pages <= small_write_fast_pages_);
        if (small_fast_write && worker_shm_) {
            worker_shm_->small_fast_puts.fetch_add(1, std::memory_order_relaxed);
        }

        const uint64_t t_chunk_ns = mflashkv_shm::monotonic_ns();
        uint64_t t_last_poll_ns = t_chunk_ns;
        uint32_t max_rem = max_link_cnt, empty_polls = 0, total_errors = 0;
        uint64_t loops = 0, aligned_loops = 0, slept_us_total = 0;
        bool any_fault = false, timed_out = false;

        while (max_rem > 0) {
            uint64_t now_ns = mflashkv_shm::monotonic_ns();
            if (!small_fast_write && shm_region_ != nullptr && empty_polls == 0) {
                uint64_t epoch_ns = std::clamp(
                    shm_region_->poll_ctrl.epoch_ns.load(std::memory_order_relaxed), kMinEpochNs, kMaxEpochNs);
                uint64_t next_tick = ((now_ns / epoch_ns) + 1ULL) * epoch_ns;
                if (next_tick - now_ns < 150000ULL) next_tick += epoch_ns;
                wait_monotonic_abs(next_tick);
                slept_us_total += (next_tick - now_ns) / 1000ULL;
                aligned_loops++;
            } else {
                uint32_t sleep_us = small_fast_write
                    ? std::min<uint32_t>(500u, std::max<uint32_t>(60u, max_rem * 4u))
                    : static_cast<uint32_t>(std::clamp(
                          ((max_rem > 255u) ? (255.0 * kTargetFill) : double(max_rem)) * pool.ewma_us_per_page,
                          double(kMinSleepUs), double(kMaxSleepUs)));
                if (empty_polls > 0) {
                    sleep_us = std::min<uint32_t>(kMaxSleepUs, std::max<uint32_t>(200u, empty_polls * 250u));
                }
                wait_monotonic_rel_us(sleep_us);
                slept_us_total += sleep_us;
            }

            if (mflashkv::ascend::poll_batches(
                    pool.dev_batches[bi], static_cast<uint32_t>(active_links),
                    1u, pool.dev_progress, pool.stream) != 0 ||
                aclrtMemcpyAsync(pool.h_progress, sizeof(mflashkv::ascend::LinkProgress) * active_links,
                                 pool.dev_progress, sizeof(mflashkv::ascend::LinkProgress) * active_links,
                                 ACL_MEMCPY_DEVICE_TO_HOST, pool.stream) != ACL_SUCCESS ||
                aclrtSynchronizeStream(pool.stream) != ACL_SUCCESS) {
                any_fault = true;
                break;
            }

            uint64_t t_now_ns = mflashkv_shm::monotonic_ns();
            uint64_t dt_us = (t_now_ns > t_last_poll_ns) ? ((t_now_ns - t_last_poll_ns) / 1000ULL) : 1ULL;
            t_last_poll_ns = t_now_ns;
            loops++;

            uint32_t next_max_rem = 0, max_done = 0, total_done = 0, err_sum = 0;
            for (size_t i = 0; i < active_links; ++i) {
                const auto& pr = pool.h_progress[i];
                if (pr.remaining > next_max_rem) next_max_rem = pr.remaining;
                if (pr.completed > max_done) max_done = pr.completed;
                total_done += pr.completed;
                err_sum += pr.errors;
                if (pr.fault) any_fault = true;
            }
            total_errors = err_sum;
            max_rem = next_max_rem;
            if (any_fault) break;

            if (total_done == 0) {
                empty_polls++;
                if ((t_now_ns - t_chunk_ns) / 1000ULL > kPollTimeoutUs) {
                    timed_out = true;
                    break;
                }
            } else {
                empty_polls = 0;
                if (max_done >= 8 && dt_us > 0) {
                    double obs = std::clamp(double(dt_us) / double(max_done), 1.0, 500.0);
                    pool.ewma_us_per_page = 0.75 * pool.ewma_us_per_page + 0.25 * obs;
                    if (max_done >= 250 && max_rem > 0) {
                        pool.ewma_us_per_page = std::max(1.0, pool.ewma_us_per_page * 0.85);
                    }
                    if (!small_fast_write) maybe_update_shared_epoch(pool.ewma_us_per_page);
                }
            }
        }

        if (worker_shm_) {
            worker_shm_->poll_loops.fetch_add(loops, std::memory_order_relaxed);
            worker_shm_->poll_aligned_loops.fetch_add(aligned_loops, std::memory_order_relaxed);
            worker_shm_->poll_sleep_us.fetch_add(slept_us_total, std::memory_order_relaxed);
        }

        if (any_fault || timed_out) {
            for (const auto& p : pages) ok_out[p.key_idx] = 0;
            return false;
        }

        if (op == mflashkv::Operation::Read && !copies.empty()) {
            for (const auto& c : copies) {
                if (aclrtMemcpyAsync(reinterpret_cast<void*>(c.user_ptr), c.len,
                                     pool.dev_staging + c.staging_off, c.len,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, pool.stream) != ACL_SUCCESS) {
                    for (const auto& p : pages) ok_out[p.key_idx] = 0;
                    return false;
                }
            }
            if (aclrtSynchronizeStream(pool.stream) != ACL_SUCCESS) {
                for (const auto& p : pages) ok_out[p.key_idx] = 0;
                return false;
            }
        }

        if (total_errors == 0) return true;

        std::vector<mflashkv::IoStatus> h_stats(total_pages);
        if (aclrtMemcpy(h_stats.data(), sizeof(mflashkv::IoStatus) * total_pages,
                        pool.dev_stats, sizeof(mflashkv::IoStatus) * total_pages,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            for (const auto& p : pages) ok_out[p.key_idx] = 0;
            return false;
        }
        for (size_t i = 0; i < total_pages; ++i) {
            if (h_stats[i].code != mflashkv::IoCode::Success) ok_out[req_key_idx[i]] = 0;
        }
        return false;
    }

    void record_error() {
        io_errors_.fetch_add(1, std::memory_order_relaxed);
        if (worker_shm_) worker_shm_->io_errors.fetch_add(1, std::memory_order_relaxed);
    }

    int device_id_;
    int physical_device_;
    int qos_priority_;
    bool disable_fua_;
    uint32_t num_disks_ = 1;
    std::string cpu_device_;
    std::string npu_eid_;
    size_t small_write_fast_pages_ = 1024;
    LinkPool read_pool_;
    LinkPool write_pool_;
    mflashkv_shm::ShmRegion* shm_region_ = nullptr;
    mflashkv_shm::WorkerShmStats* worker_shm_ = nullptr;

    std::atomic<uint64_t> get_calls_{0}, get_bytes_{0}, get_pages_{0}, get_zc_pages_{0};
    std::atomic<uint64_t> put_calls_{0}, put_bytes_{0}, put_pages_{0}, put_zc_pages_{0};
    std::atomic<uint64_t> io_errors_{0};
};

PYBIND11_MODULE(_ext, m) {
    m.doc() = "Ascend 950DT/950PR MFlashKV AIV/UDMA engine and POSIX SHM index";
    m.def("auto_detect_npu_eid", &auto_detect_npu_eid, py::arg("phy_dev"), py::arg("pattern"));
    m.def("calc_num_blocks", &MFlashKVEngine::calc_num_blocks, py::arg("sizes"));

    py::class_<PyShmMetaClient>(m, "ShmMetaClient")
        .def(py::init<const std::string&, uint64_t, bool, uint32_t>(),
             py::arg("shm_name") = "/mflashkv_meta",
             py::arg("max_blocks") = mflashkv_shm::kDefaultMaxBlocks,
             py::arg("reset") = false,
             py::arg("num_disks") = 1)
        .def("exists", &PyShmMetaClient::exists, py::arg("keys"))
        .def("clear", &PyShmMetaClient::clear)
        .def("reset_stats", &PyShmMetaClient::reset_stats)
        .def("get_stats", &PyShmMetaClient::get_stats)
        .def("close", &PyShmMetaClient::close);

    py::class_<MFlashKVEngine>(m, "MFlashKVEngine")
        .def(py::init<int, const std::string&, const std::string&,
                      const std::vector<std::string>&, const std::vector<std::string>&,
                      int, int, bool>(),
             py::arg("device_id"),
             py::arg("cpu_device"),
             py::arg("npu_eid"),
             py::arg("read_ep_paths"),
             py::arg("write_ep_paths"),
             py::arg("physical_device") = -1,
             py::arg("qos_priority") = 0,
             py::arg("disable_fua") = true)
        .def(py::init<int, const std::string&, const std::string&,
                      const std::vector<std::vector<std::string>>&,
                      const std::vector<std::vector<std::string>>&,
                      int, int, bool>(),
             py::arg("device_id"),
             py::arg("cpu_device"),
             py::arg("npu_eid"),
             py::arg("disk_read_ep_paths"),
             py::arg("disk_write_ep_paths"),
             py::arg("physical_device") = -1,
             py::arg("qos_priority") = 0,
             py::arg("disable_fua") = true)
        .def("attach_shm", &MFlashKVEngine::attach_shm, py::arg("meta"))
        .def("meta_get", &MFlashKVEngine::meta_get,
             py::arg("meta"), py::arg("keys"), py::arg("addrs"), py::arg("sizes"))
        .def("meta_put", &MFlashKVEngine::meta_put,
             py::arg("meta"), py::arg("keys"), py::arg("addrs"), py::arg("sizes"))
        .def("get_stats", &MFlashKVEngine::get_stats)
        .def("close", &MFlashKVEngine::close);
}

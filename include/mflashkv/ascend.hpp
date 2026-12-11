#pragma once
#include "batch.hpp"
#include "urma_uapi.h"
#include <acl/acl_rt.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace mflashkv::ascend {
struct Connection;

struct LinkOptions {
    unsigned physical_device = 0;     // physical NPU ID used by HCCP
    const char* cpu_device = nullptr; // local CPU URMA device exporting the target
    const char* source_eid = nullptr; // NPU source EID, in IPv6 text form
    uint64_t first_block = 0;
    uint64_t block_count = 0;         // zero selects the remainder of the namespace
    uint32_t max_polls = 100000;      // stale NVMe CQ polls per wave
    bool disable_fua = false;         // opt-in FUA bypass for volatile KV caches
};

struct alignas(64) LinkProgress {
    uint32_t completed;               // pages retired during this poll_batches call
    uint32_t remaining;               // total pages still not retired in current batch
    uint32_t errors;                  // cumulative NVMe/transport errors in current batch
    uint32_t fault;                   // non-zero if transport faulted
};

struct IoLink {
    IoLinkDevice* device = nullptr;   // store in IoBatch::link
    Connection* connection = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};

size_t link_storage_bytes();
// Find the first NPU EID on physical_device matching substring pattern.
[[nodiscard]] int find_npu_eid(unsigned physical_device, const char* pattern,
                               char* out, size_t out_bytes);
[[nodiscard]] int open_link(const LinkOptions&, const mflashkv_urma_endpoint&,
                            void* registered_link_storage, IoLink*);
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_link(IoLink*);

// One AIV worker per link. Use the same ordered stream for submit and finish/poll.
[[nodiscard]] int submit_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream, Operation op);
[[nodiscard]] int finish_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream);
// Non-spinning sliding-window poll: retires ready CQEs, pulls completed read pages,
// refills freed NVMe SQ slots, writes per-link LinkProgress, and exits immediately
// so AIV cores remain free for concurrent NPU compute (MIX_AIC / FIA).
[[nodiscard]] int poll_batches(const IoBatch* batches, uint32_t num_batches,
                               uint32_t max_polls, LinkProgress* progress,
                               aclrtStream stream);
} // namespace mflashkv::ascend

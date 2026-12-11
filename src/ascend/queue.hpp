#pragma once
#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"
#include <cstddef>

namespace mflashkv::ascend {
constexpr unsigned depth = 256;
constexpr unsigned page_bytes = kBlockBytes;
using Request = IoRequest;
using Status = IoStatus;
using Result = IoCode;

struct alignas(64) Doorbell {
    uint32_t value;
};
struct Geometry {
    uint64_t first_block, block_count;
    uint32_t nsid, qid, lba_bytes;
    uint64_t slot_dma[depth];
};

// Private per-link state. All mutable ring state sits before `staging` so a single
// targeted cache-line range covers cross-launch AIV core migration coherency.
struct Link {
    uint32_t tail, head, sq_head, phase;
    uint32_t batch_count, submitted, completed, inflight;
    uint32_t opcode, fault, error_count, disable_fua;
    uint32_t free_head, free_tail, free_count, reserved_hdr;
    uint16_t free_ring[depth];
    uint32_t slot_req_idx[depth];
    uint8_t slot_busy[depth];
    uint8_t slot_gen[depth];
    // End of mutable header (offsetof(Link, geometry))
    alignas(64) Geometry geometry;
    alignas(64) nvme::Command staging[depth];
    alignas(64) nvme::Completion snapshot[depth];
    Doorbell doorbell;
    alignas(64) uint32_t ordering_word;
};
int initialize_link(Link& image, const Geometry& geometry, uint16_t first_cid = 0);
} // namespace mflashkv::ascend

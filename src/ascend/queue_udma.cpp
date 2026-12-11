#include "kernel_operator.h"
#include "shmem.h"
#include "gm2gm/engine/shmemi_device_udma.h"
#include "mflashkv/ascend.hpp"
#include "udma.hpp"
#include "queue_protocol.hpp"
#include <cerrno>
#include <cstddef>

#ifndef MFLASHKV_PUBLISH_SINGLE_CQE
#define MFLASHKV_PUBLISH_SINGLE_CQE 1
#endif

namespace mflashkv::ascend {

// One AIV owns the dedicated HCCP jetty from publication through retirement.
class UdmaTransfers {
    __gm__ UdmaEndpoint& endpoint_;
    static constexpr uint32_t odr_flag = 2u;
    static constexpr uint32_t fence_flag = 1u << 3;
    static constexpr uint32_t completion = 1u << 5;
    static constexpr uint32_t inline_flag = 0x40u;
    static constexpr uint32_t control_flags = odr_flag | fence_flag | completion;
    static constexpr unsigned max_wqes_per_submit = 200u;

    __aicore__ void prepare(uint32_t head, bool write, unsigned region, unsigned offset,
                            __gm__ const void* local, unsigned bytes, uint32_t flags) {
        auto& q = endpoint_.queue;
        const auto& r = endpoint_.regions[region];
        auto* wqe = (__gm__ uint64_t*)(q.sq + (head % q.sq_depth) * 64);

        const uint32_t dw0 = (flags << 16) | (1u << 28) | (1u << 29);
        const uint32_t dw1 = (write ? 3u : 6u) << 8;
        const uint32_t dw2 = endpoint_.tpn | (1u << 24);
        wqe[0] = uint64_t(dw0) | (uint64_t(dw1) << 32);
        wqe[1] = uint64_t(dw2) | (uint64_t(r.tid) << 32);
        wqe[2] = r.eid[0];
        wqe[3] = r.eid[1];
        wqe[4] = r.token;
        wqe[5] = r.address + offset;
        wqe[6] = bytes;
        wqe[7] = (uint64_t)local;
        dcci_cacheline((GM_ADDR)wqe);
    }

    // 4-byte inline UDMA WRITE (sge_num=0, inline_msg_len=4, inline payload at offset 48).
    __aicore__ void prepare_inline_u32(uint32_t head, unsigned region, unsigned offset,
                                       uint32_t value, uint32_t flags) {
        auto& q = endpoint_.queue;
        const auto& r = endpoint_.regions[region];
        auto* wqe = (__gm__ uint64_t*)(q.sq + (head % q.sq_depth) * 64);

        const uint32_t flg = flags | inline_flag;
        const uint32_t dw0 = (flg << 16) | (1u << 28) | (1u << 29);
        const uint32_t dw1 = (3u << 8) | (4u << 22);
        const uint32_t dw2 = endpoint_.tpn; // sge_num = 0 for inline
        wqe[0] = uint64_t(dw0) | (uint64_t(dw1) << 32);
        wqe[1] = uint64_t(dw2) | (uint64_t(r.tid) << 32);
        wqe[2] = r.eid[0];
        wqe[3] = r.eid[1];
        wqe[4] = r.token;
        wqe[5] = r.address + offset;
        wqe[6] = uint64_t(value);
        wqe[7] = 0;
        dcci_cacheline((GM_ADDR)wqe);
    }

    // Only the last WQE requests a completion. A successful checkpoint retires the group.
    __aicore__ bool submit_and_wait(uint32_t head) {
        auto& q = endpoint_.queue;
        q.head = head;
        dcci_cacheline((GM_ADDR)&q.head);
        st_dev(head, (__gm__ uint32_t*)q.sqdb, 0);

        const uint32_t tail = q.tail;
        auto* cqe = (__gm__ volatile uint32_t*)(q.cq + (tail % q.cq_depth) * 64);
        for (unsigned retry = 0; retry < 1000000; ++retry) {
            dcci_cacheline((GM_ADDR)cqe);
            const uint32_t word = cqe[0];
            if (((word >> 2) & 1) == ((tail / q.cq_depth) & 1))
                continue;
            if (word >> 16)
                return false;
            q.tail = tail + 1;
            st_dev(q.tail & 0xffffff, (__gm__ uint32_t*)q.cqdb, 0);
            dcci_cacheline((GM_ADDR)&q.tail);
            return true;
        }
        return false;
    }

  public:
    __aicore__ explicit UdmaTransfers(__gm__ UdmaEndpoint& endpoint) : endpoint_(endpoint) {}

    // Targeted cache-line read of NVMe CQ snapshot (zero dcci_entire_cache).
    __aicore__ bool read_cq(unsigned head_idx, __gm__ nvme::Completion* dst, unsigned n) {
        const unsigned bytes = n * sizeof(*dst);
        const uint32_t head = endpoint_.queue.head;
        prepare(head, false, MFLASHKV_URMA_CQ, head_idx * sizeof(*dst), dst, bytes, control_flags);
        dcci_cachelines((GM_ADDR)dst, bytes - 1);
        if (!submit_and_wait(head + 1))
            return false;
        dcci_cachelines((GM_ADDR)dst, bytes - 1);
        return true;
    }

    __aicore__ bool flush_read_run(uint32_t& head, unsigned& queued, bool& in_run,
                                   unsigned run_slot, uintptr_t run_addr, unsigned run_pages,
                                   bool is_last) {
        if (!in_run)
            return true;
        const bool need_cqe = is_last || (queued + 1 >= max_wqes_per_submit);
        prepare(head++, false, MFLASHKV_URMA_DATA, run_slot * page_bytes,
                reinterpret_cast<__gm__ const void*>(run_addr),
                run_pages * page_bytes, need_cqe ? completion : 0u);
        queued++;
        in_run = false;
        if (need_cqe) {
            if (!submit_and_wait(head))
                return false;
            head = endpoint_.queue.head;
            queued = 0;
        }
        return true;
    }

    // Opt-1 + Opt-3: Bitmask-sorted contiguous run coalescing for Read pages, zero dcci_entire_cache.
    __aicore__ bool read_pages_mask(__gm__ const Request* requests,
                                    __gm__ const uint32_t* slot_req_idx,
                                    const uint32_t read_mask[8]) {
        uint32_t head = endpoint_.queue.head;
        unsigned queued = 0;
        bool in_run = false;
        unsigned run_slot = 0;
        uintptr_t run_addr = 0;
        unsigned run_pages = 0;

        for (unsigned w = 0; w < 8; ++w) {
            uint32_t m = read_mask[w];
            while (m) {
                const unsigned b = __builtin_ctz(m);
                m &= m - 1u;
                const unsigned slot = (w << 5) | b;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(requests[slot_req_idx[slot]].address);
                if (in_run && slot == run_slot + run_pages && addr == run_addr + uintptr_t(run_pages) * page_bytes) {
                    run_pages++;
                } else {
                    if (in_run && !flush_read_run(head, queued, in_run, run_slot, run_addr, run_pages, false))
                        return false;
                    in_run = true;
                    run_slot = slot;
                    run_addr = addr;
                    run_pages = 1;
                }
            }
        }
        return flush_read_run(head, queued, in_run, run_slot, run_addr, run_pages, true);
    }

    // Opt-1 + Opt-2 + Opt-3: Coalesced write_pages + chained publish + inline CQDB/SQDB.
    __aicore__ bool publish_chain(bool ring_cqdb, uint32_t cq_head_val, bool is_write,
                                  __gm__ const Request* r, const uint16_t* slots,
                                  const uint32_t* req_indices, unsigned sq_tail,
                                  __gm__ nvme::Command* staging, unsigned n,
                                  uint32_t new_sq_tail, __gm__ uint32_t* ordering_word) {
        dcci_cachelines((GM_ADDR)staging, n * sizeof(nvme::Command) - 1);

        uint32_t head = endpoint_.queue.head;
        unsigned queued = 0;

        if (ring_cqdb) {
            prepare_inline_u32(head++, MFLASHKV_URMA_CQDB, 0, cq_head_val, odr_flag);
            queued++;
        }

        if (is_write) {
            unsigned i = 0;
            while (i < n) {
                const unsigned run_slot = slots[i];
                const uintptr_t run_addr = reinterpret_cast<uintptr_t>(r[req_indices[i]].address);
                unsigned run_pages = 1;
                while (i + run_pages < n &&
                       slots[i + run_pages] == run_slot + run_pages &&
                       reinterpret_cast<uintptr_t>(r[req_indices[i + run_pages]].address) ==
                           run_addr + uintptr_t(run_pages) * page_bytes) {
                    run_pages++;
                }
                if (queued >= max_wqes_per_submit) {
                    // Flush sub-batch cleanly so UDMA SQ never overflows even on 100% scattered 4K writes.
                    prepare(head++, true, MFLASHKV_URMA_DATA, run_slot * page_bytes,
                            reinterpret_cast<__gm__ const void*>(run_addr),
                            run_pages * page_bytes, completion);
                    if (!submit_and_wait(head))
                        return false;
                    head = endpoint_.queue.head;
                    queued = 0;
                } else {
                    prepare(head++, true, MFLASHKV_URMA_DATA, run_slot * page_bytes,
                            reinterpret_cast<__gm__ const void*>(run_addr),
                            run_pages * page_bytes, 0u);
                    queued++;
                }
                i += run_pages;
            }
        }

        const unsigned first = n < depth - sq_tail ? n : depth - sq_tail;
        prepare(head++, true, MFLASHKV_URMA_SQ, sq_tail * sizeof(nvme::Command),
                staging, first * sizeof(nvme::Command), odr_flag);
        if (n > first) {
            prepare(head++, true, MFLASHKV_URMA_SQ, 0,
                    staging + first, (n - first) * sizeof(nvme::Command), odr_flag);
        }

        const unsigned last_sq = nvme::ring_advance(sq_tail, n - 1, depth);
#if MFLASHKV_PUBLISH_SINGLE_CQE
        // 1-CQE chain: fence orders prior write_pages + write_sq before read_sq_word,
        // and fence on inline SQDB orders read_sq_word completion before NVMe doorbell.
        prepare(head++, false, MFLASHKV_URMA_SQ, last_sq * sizeof(nvme::Command),
                ordering_word, sizeof(*ordering_word), odr_flag | fence_flag);
        prepare_inline_u32(head++, MFLASHKV_URMA_SQDB, 0, new_sq_tail,
                           odr_flag | fence_flag | completion);
        return submit_and_wait(head);
#else
        // 2-CQE conservative fallback: wait CQE on read_sq_word, then ring inline SQDB.
        prepare(head++, false, MFLASHKV_URMA_SQ, last_sq * sizeof(nvme::Command),
                ordering_word, sizeof(*ordering_word), odr_flag | fence_flag | completion);
        if (!submit_and_wait(head))
            return false;
        head = endpoint_.queue.head;
        prepare_inline_u32(head++, MFLASHKV_URMA_SQDB, 0, new_sq_tail,
                           odr_flag | fence_flag | completion);
        return submit_and_wait(head);
#endif
    }

    __aicore__ bool ring_cqdb_inline(uint32_t cq_head_val) {
        const uint32_t head = endpoint_.queue.head;
        prepare_inline_u32(head, MFLASHKV_URMA_CQDB, 0, cq_head_val, control_flags);
        return submit_and_wait(head + 1);
    }
};

__aicore__ inline void sync_link_state_cache(__gm__ DeviceLink* dev) {
    dcci_cachelines((GM_ADDR)&dev->link, offsetof(Link, geometry) - 1);
    dcci_cachelines((GM_ADDR)&dev->endpoint.queue, sizeof(dev->endpoint.queue) - 1);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_submit_kernel(GM_ADDR batches,
                                                                                       uint8_t op) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    sync_link_state_cache(dev);
    UdmaTransfers xfer(dev->endpoint);
    const uint32_t n = *b.requests.count;
    protocol::submit(xfer, &dev->link, b.requests.items, b.results, n, b.requests.capacity, op);
    sync_link_state_cache(dev);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_finish_kernel(GM_ADDR batches) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    sync_link_state_cache(dev);
    UdmaTransfers xfer(dev->endpoint);
    protocol::finish(xfer, &dev->link, b.requests.items, b.results, dev->max_polls);
    if (dev->link.error_count > 0 && dev->link.batch_count > 0) {
        dcci_cachelines((GM_ADDR)b.results, dev->link.batch_count * sizeof(Status) - 1);
    }
    sync_link_state_cache(dev);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_poll_kernel(GM_ADDR batches,
                                                                                     uint32_t max_polls,
                                                                                     GM_ADDR progress_out) {
    const uint32_t idx = AscendC::GetBlockIdx();
    const auto& b = ((__gm__ const IoBatch*)batches)[idx];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    sync_link_state_cache(dev);
    UdmaTransfers xfer(dev->endpoint);
    const auto ps = protocol::poll_step(xfer, &dev->link, b.requests.items, b.results, max_polls);
    if (ps.errors > 0 && dev->link.batch_count > 0) {
        dcci_cachelines((GM_ADDR)b.results, dev->link.batch_count * sizeof(Status) - 1);
    }
    sync_link_state_cache(dev);
    if (progress_out) {
        auto* out = ((__gm__ LinkProgress*)progress_out) + idx;
        out->completed = ps.completed_this_call;
        out->remaining = ps.remaining;
        out->errors = ps.errors;
        out->fault = ps.fault;
        dcci_cacheline((GM_ADDR)out);
    }
}

static int launch(const void* symbol, uint32_t blocks, aclrtStream stream, void** args) {
    aclrtFuncHandle fn;
    if (aclrtGetFuncBySymbol(symbol, &fn) != ACL_SUCCESS)
        return -EIO;
    return aclrtLaunchKernelWithArgsArray(fn, blocks, stream, nullptr, args) == ACL_SUCCESS ? 0 : -EIO;
}

int submit_batches(const IoBatch* batches, uint32_t n, aclrtStream stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    uint8_t opcode = op == Operation::Read ? nvme::kRead : nvme::kWrite;
    void* args[] = {&batches, &opcode};
    return launch(reinterpret_cast<const void*>(udma_submit_kernel), n, stream, args);
}

int finish_batches(const IoBatch* batches, uint32_t n, aclrtStream stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    void* args[] = {&batches};
    return launch(reinterpret_cast<const void*>(udma_finish_kernel), n, stream, args);
}

int poll_batches(const IoBatch* batches, uint32_t n, uint32_t max_polls,
                 LinkProgress* progress, aclrtStream stream) {
    if (!n)
        return 0;
    if (!batches || !max_polls)
        return -EINVAL;
    void* args[] = {&batches, &max_polls, &progress};
    return launch(reinterpret_cast<const void*>(udma_poll_kernel), n, stream, args);
}

} // namespace mflashkv::ascend

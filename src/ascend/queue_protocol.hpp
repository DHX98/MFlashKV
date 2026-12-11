#pragma once
#include "queue.hpp"

#if defined(__CCE_AICORE__)
#define MFLASH_QUEUE_FN __aicore__
#define MFLASH_QUEUE_GM __gm__
#else
#define MFLASH_QUEUE_FN
#define MFLASH_QUEUE_GM
#endif

namespace mflashkv::ascend::protocol {

MFLASH_QUEUE_FN inline void set_status(MFLASH_QUEUE_GM Status& s, Result code, uint16_t raw = 0) {
    s.code = code;
    s.nvme_sct = (raw >> 9) & 7;
    s.nvme_sc = uint8_t(raw >> 1);
    s.reserved = 0;
}

MFLASH_QUEUE_FN inline void fill_status(MFLASH_QUEUE_GM Status* s, unsigned n, Result code) {
    for (unsigned i = 0; i < n; ++i)
        set_status(s[i], code);
}

MFLASH_QUEUE_FN inline void fail_remaining(MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM Status* s) {
    l->fault = 1;
    for (unsigned slot = 0; slot < depth; ++slot) {
        if (l->slot_busy[slot]) {
            set_status(s[l->slot_req_idx[slot]], Result::TransportError);
            l->error_count++;
            l->slot_busy[slot] = 0;
        }
    }
    for (unsigned idx = l->submitted; idx < l->batch_count; ++idx) {
        set_status(s[idx], Result::TransportError);
        l->error_count++;
    }
    l->inflight = 0;
    l->completed = l->batch_count;
}

MFLASH_QUEUE_FN inline uint32_t sq_free_slots(MFLASH_QUEUE_GM const Link* l) {
    return (l->sq_head + depth - 1u - l->tail) % depth;
}

// Pop `n` slots from free_ring, populate NVMe SQ staging commands, and publish
// `[optional unsignaled CQDB] + [coalesced write_pages] + [write_sq] + [read_sq_word] + [inline SQDB]`.
template <class Transport>
MFLASH_QUEUE_FN inline bool publish_window(Transport& xfer, MFLASH_QUEUE_GM Link* l,
                                           MFLASH_QUEUE_GM const Request* r, MFLASH_QUEUE_GM Status* s,
                                           unsigned n, bool ring_cqdb, uint32_t cq_head_val) {
    const unsigned lbas = page_bytes / l->geometry.lba_bytes;
    const unsigned sq_tail = l->tail;
    const uint8_t op = static_cast<uint8_t>(l->opcode);
    const bool disable_fua = l->disable_fua != 0;

    uint16_t slots[depth];
    uint32_t req_indices[depth];
    uint32_t fhead = l->free_head;
    const uint32_t base_req = l->submitted;

    for (unsigned i = 0; i < n; ++i) {
        const uint32_t req_idx = base_req + i;
        const uint64_t block = r[req_idx].block_id;
        if (block >= l->geometry.block_count) {
            set_status(s[req_idx], Result::NotCompleted);
            l->error_count++;
            return false;
        }
        const uint16_t slot = l->free_ring[fhead];
        fhead = (fhead + 1u) & (depth - 1u);
        slots[i] = slot;
        req_indices[i] = req_idx;
        const uint16_t cid = static_cast<uint16_t>((uint32_t(l->slot_gen[slot]) << 8) | uint32_t(slot));
        nvme::fill_rw(l->staging[i], op, cid, l->geometry.nsid,
                      l->geometry.slot_dma[slot], l->geometry.first_block + block, lbas, disable_fua);
    }

    const uint32_t new_sq_tail = nvme::ring_advance(sq_tail, n, depth);
    if (!xfer.publish_chain(ring_cqdb, cq_head_val, op == nvme::kWrite, r, slots, req_indices,
                            sq_tail, l->staging, n, new_sq_tail, &l->ordering_word)) {
        l->fault = 1;
        return false;
    }

    // Commit slot ownership only after publish succeeded.
    for (unsigned i = 0; i < n; ++i) {
        const uint16_t slot = slots[i];
        l->slot_busy[slot] = 1;
        l->slot_req_idx[slot] = req_indices[i];
    }
    l->free_head = fhead;
    l->free_count -= n;
    l->tail = new_sq_tail;
    l->submitted += n;
    l->inflight += n;
    return true;
}

template <class Transport>
MFLASH_QUEUE_FN inline void submit(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned n, unsigned capacity, uint8_t op) {
    l->batch_count = n;
    l->submitted = 0;
    l->completed = 0;
    l->inflight = 0;
    l->error_count = 0;
    if (!n)
        return;
    if (l->fault || n > capacity || (op != nvme::kRead && op != nvme::kWrite)) {
        const unsigned lim = n < capacity ? n : capacity;
        fill_status(s, lim, l->fault ? Result::TransportError : Result::NotCompleted);
        l->error_count = lim;
        l->completed = n;
        return;
    }
    l->opcode = op;
    const uint32_t sq_free = sq_free_slots(l);
    unsigned wave = n;
    if (l->free_count < wave) wave = l->free_count;
    if (sq_free < wave) wave = sq_free;
    if (!wave || !publish_window(xfer, l, r, s, wave, false, 0)) {
        fail_remaining(l, s);
    }
}

struct PollStats {
    uint32_t completed_this_call;
    uint32_t remaining;
    uint32_t errors;
    uint32_t fault;
};

// Perform up to `max_polls` CQ checks. For non-spinning yielding mode, `max_polls == 1`
// performs a single CQ sweep (handling wrap once), pulls ready read pages with bitmask-sorted
// contiguous coalescing, refills freed slots in a single chained publish, and returns immediately.
template <class Transport>
MFLASH_QUEUE_FN inline PollStats poll_step(Transport& xfer, MFLASH_QUEUE_GM Link* l,
                                           MFLASH_QUEUE_GM const Request* r, MFLASH_QUEUE_GM Status* s,
                                           unsigned max_polls) {
    PollStats ps{0, 0, l->error_count, l->fault};
    if (l->fault || l->completed >= l->batch_count) {
        ps.remaining = 0;
        return ps;
    }

    unsigned stale = 0;
    while (l->completed < l->batch_count && stale < max_polls) {
        uint32_t done_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t read_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned total_ready = 0;
        unsigned read_count = 0;
        bool invalid = false;
        bool transport_err = false;

        // Read up to 2 contiguous CQ segments to handle a single ring wrap cleanly in one pass.
        for (unsigned seg = 0; seg < 2 && l->inflight > total_ready; ++seg) {
            const unsigned left_inflight = l->inflight - total_ready;
            const unsigned n_cq = left_inflight < (depth - l->head) ? left_inflight : (depth - l->head);
            if (!xfer.read_cq(l->head, l->snapshot, n_cq)) {
                transport_err = true;
                break;
            }
            unsigned seg_ready = 0;
            for (; seg_ready < n_cq; ++seg_ready) {
                const auto& c = l->snapshot[seg_ready];
                if ((c.status & 1u) != l->phase)
                    break;
                const unsigned slot = c.cid & 0xFFu;
                const unsigned c_gen = c.cid >> 8;
                if (c.sq_id != l->geometry.qid || c.sq_head >= depth || slot >= depth ||
                    !l->slot_busy[slot] || l->slot_gen[slot] != c_gen) {
                    invalid = true;
                    break;
                }
                l->sq_head = c.sq_head;
                l->slot_busy[slot] = 0;
                l->slot_gen[slot] = static_cast<uint8_t>((c_gen + 1u) % 255u);
                const uint32_t bit = 1u << (slot & 31u);
                done_mask[slot >> 5] |= bit;

                const uint32_t req_idx = l->slot_req_idx[slot];
                if (c.status >> 1) {
                    set_status(s[req_idx], Result::NvmeError, c.status);
                    l->error_count++;
                } else if (l->opcode == nvme::kRead) {
                    read_mask[slot >> 5] |= bit;
                    read_count++;
                } else {
                    set_status(s[req_idx], Result::Success);
                }
            }
            total_ready += seg_ready;
            l->head += seg_ready;
            if (l->head == depth) {
                l->head = 0;
                l->phase ^= 1u;
            }
            if (invalid || seg_ready < n_cq)
                break; // No more ready entries in CQ
        }

        if (transport_err || invalid) {
            fail_remaining(l, s);
            break;
        }

        if (total_ready == 0) {
            ++stale;
            if (max_polls == 1)
                break;
            continue;
        }
        stale = 0;

        // Pull all ready read pages in ascending slot order (coalesced into contiguous UDMA WQEs).
        if (read_count > 0) {
            if (!xfer.read_pages_mask(r, l->slot_req_idx, read_mask)) {
                fail_remaining(l, s);
                break;
            }
            for (unsigned w = 0; w < 8; ++w) {
                uint32_t m = read_mask[w];
                while (m) {
                    const unsigned b = __builtin_ctz(m);
                    m &= m - 1u;
                    const unsigned slot = (w << 5) | b;
                    set_status(s[l->slot_req_idx[slot]], Result::Success);
                }
            }
        }

        // Return retired slots to free_ring in ascending order to maximize future contiguity.
        uint32_t ftail = l->free_tail;
        for (unsigned w = 0; w < 8; ++w) {
            uint32_t m = done_mask[w];
            while (m) {
                const unsigned b = __builtin_ctz(m);
                m &= m - 1u;
                l->free_ring[ftail] = static_cast<uint16_t>((w << 5) | b);
                ftail = (ftail + 1u) & (depth - 1u);
            }
        }
        l->free_tail = ftail;
        l->free_count += total_ready;
        l->completed += total_ready;
        l->inflight -= total_ready;
        ps.completed_this_call += total_ready;

        // Sliding-window refill: chain unsignaled inline CQDB + next commands if remaining.
        const uint32_t unsubmitted = l->batch_count - l->submitted;
        const uint32_t sq_free = sq_free_slots(l);
        uint32_t to_submit = unsubmitted;
        if (l->free_count < to_submit) to_submit = l->free_count;
        if (sq_free < to_submit) to_submit = sq_free;

        if (to_submit > 0) {
            if (!publish_window(xfer, l, r, s, to_submit, true, l->head)) {
                fail_remaining(l, s);
                break;
            }
        } else {
            // Nothing left to submit (or SQ temporarily full): commit CQ head via inline CQDB.
            if (!xfer.ring_cqdb_inline(l->head)) {
                fail_remaining(l, s);
                break;
            }
        }

        // In non-spinning yielding mode (max_polls == 1), return right after one retire+refill burst!
        if (max_polls == 1)
            break;
    }

    if (stale >= max_polls && max_polls > 1 && l->completed < l->batch_count) {
        fail_remaining(l, s);
    }

    ps.remaining = l->batch_count - l->completed;
    ps.errors = l->error_count;
    ps.fault = l->fault;
    return ps;
}

template <class Transport>
MFLASH_QUEUE_FN inline void finish(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned max_polls) {
    (void)poll_step(xfer, l, r, s, max_polls);
}

} // namespace mflashkv::ascend::protocol
#undef MFLASH_QUEUE_FN
#undef MFLASH_QUEUE_GM

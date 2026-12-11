#include "queue.hpp"
#include <cerrno>
#include <limits>

namespace mflashkv::ascend {
int initialize_link(Link& image, const Geometry& g, uint16_t first_cid)
{
    if (first_cid == UINT16_MAX || !g.nsid || !g.qid || g.qid > UINT16_MAX || !g.block_count ||
        (g.lba_bytes != 512 && g.lba_bytes != 1024 && g.lba_bytes != 2048 && g.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t last_block = std::numeric_limits<uint64_t>::max() / (page_bytes / g.lba_bytes);
    if (g.first_block > last_block || g.block_count - 1 > last_block - g.first_block)
        return -ERANGE;
    image = {};
    image.geometry = g;
    image.phase = 1;
    image.free_head = 0;
    image.free_tail = depth - 1;
    image.free_count = depth - 1;
    for (unsigned i = 0; i < depth - 1; ++i)
        image.free_ring[i] = static_cast<uint16_t>(i);
    const uint8_t init_gen = static_cast<uint8_t>(first_cid % 255u);
    for (unsigned i = 0; i < depth; ++i)
        image.slot_gen[i] = init_gen;
    return 0;
}
} // namespace mflashkv::ascend

#include "shm_meta.hpp"

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace mflashkv_shm;

static std::string unique_shm(const char* tag) {
    return std::string("/mflashkv_ut_") + tag + "_" + std::to_string(::getpid());
}

static void cleanup_shm(const std::string& name) {
    shm_unlink(name.c_str());
    std::string lock_path = "/dev/shm/" + name.substr(1) + ".initlock";
    ::unlink(lock_path.c_str());
}

static void test_basic_lifecycle_and_pin_unpin() {
    std::string name = unique_shm("basic");
    {
        ShmMetaClient client(name, kDefaultStartBlock + 512, true);
        KeyHash128 h1 = hash_key128("block_alpha", 11);
        KeyHash128 h2 = hash_key128("block_beta", 10);
        KeyHash128 keys[2] = {h1, h2};
        uint32_t nblks[2] = {64, 64};
        int64_t lbas[2] = {-1, -1};

        uint32_t ep = client.alloc_put_batch(keys, nblks, 2, lbas);
        assert(lbas[0] >= static_cast<int64_t>(kDefaultStartBlock));
        assert(lbas[1] >= static_cast<int64_t>(kDefaultStartBlock));
        assert(lbas[0] + 64 == lbas[1] || lbas[1] + 64 == lbas[0]);

        uint8_t ok[2] = {1, 0};
        client.commit_put_batch(keys, ok, 2, ep);

        int ex[2] = {-1, -1};
        client.exists_batch(keys, 2, ex);
        assert(ex[0] == 1 && ex[1] == 0);

        int64_t glbas[2] = {-1, -1};
        uint32_t gnb[2] = {0, 0};
        client.lookup_get_batch(keys, 2, glbas, gnb);
        assert(glbas[0] == lbas[0] && gnb[0] == 64);
        assert(glbas[1] == -1 && gnb[1] == 0);
        assert(client.region()->pinned_readers_total.load() == 1);

        client.release_get_batch(&keys[0], 1);
        assert(client.region()->pinned_readers_total.load() == 0);
    }
    cleanup_shm(name);
    std::printf("PASS test_basic_lifecycle_and_pin_unpin\n");
}

static void test_eviction_skips_pinned_active_readers() {
    std::string name = unique_shm("pin_evict");
    // Exact capacity for 4 extents of 100 blocks each (400 blocks total).
    {
        ShmMetaClient client(name, kDefaultStartBlock + 400, true);
        std::vector<KeyHash128> keys;
        for (int i = 0; i < 6; ++i) {
            std::string s = "evict_key_" + std::to_string(i);
            keys.push_back(hash_key128(s.data(), s.size()));
        }

        // Fill capacity with keys[0..3].
        std::vector<uint32_t> nblks(4, 100);
        std::vector<int64_t> lbas(4, -1);
        uint32_t ep = client.alloc_put_batch(keys.data(), nblks.data(), 4, lbas.data());
        std::vector<uint8_t> ok(4, 1);
        client.commit_put_batch(keys.data(), ok.data(), 4, ep);
        for (int i = 0; i < 4; ++i) assert(lbas[i] >= static_cast<int64_t>(kDefaultStartBlock));

        // Pin keys[0] and keys[1] as active in-flight readers.
        int64_t pin_lbas[2] = {-1, -1};
        client.lookup_get_batch(keys.data(), 2, pin_lbas, nullptr);
        assert(pin_lbas[0] == lbas[0] && pin_lbas[1] == lbas[1]);
        assert(client.region()->pinned_readers_total.load() == 2);

        // Allocate keys[4] and keys[5]: eviction MUST reclaim unpinned keys[2..3]
        // and MUST NOT evict pinned keys[0..1].
        uint32_t nb2[2] = {100, 100};
        int64_t new_lbas[2] = {-1, -1};
        uint32_t ep2 = client.alloc_put_batch(&keys[4], nb2, 2, new_lbas);
        assert(new_lbas[0] >= static_cast<int64_t>(kDefaultStartBlock));
        assert(new_lbas[1] >= static_cast<int64_t>(kDefaultStartBlock));
        // Neither newly allocated LBA may overlap pinned readers!
        assert(new_lbas[0] != pin_lbas[0] && new_lbas[0] != pin_lbas[1]);
        assert(new_lbas[1] != pin_lbas[0] && new_lbas[1] != pin_lbas[1]);
        uint8_t ok2[2] = {1, 1};
        client.commit_put_batch(&keys[4], ok2, 2, ep2);

        int ex[4] = {0, 0, 0, 0};
        client.exists_batch(keys.data(), 4, ex);
        assert(ex[0] == 1 && ex[1] == 1); // Pinned keys survived eviction!
        assert(ex[2] == 0 && ex[3] == 0); // Unpinned keys were evicted!
        assert(client.region()->evict_skipped_pinned.load() >= 2);

        // Now unpin keys[0..1]; subsequent allocation MUST succeed by evicting them.
        client.release_get_batch(keys.data(), 2);
        assert(client.region()->pinned_readers_total.load() == 0);

        KeyHash128 extra = hash_key128("after_unpin", 11);
        uint32_t nb1 = 100;
        int64_t lba_extra = -1;
        uint32_t ep3 = client.alloc_put_batch(&extra, &nb1, 1, &lba_extra);
        assert(lba_extra >= static_cast<int64_t>(kDefaultStartBlock));
        uint8_t ok1 = 1;
        client.commit_put_batch(&extra, &ok1, 1, ep3);
    }
    cleanup_shm(name);
    std::printf("PASS test_eviction_skips_pinned_active_readers\n");
}

static void test_sigkill_shard_lock_recovery() {
    std::string name = unique_shm("sigkill");
    {
        ShmMetaClient parent(name, kDefaultStartBlock + 1024, true);
        KeyHash128 target = hash_key128("shard_crash_key", 15);
        uint32_t shard = static_cast<uint32_t>(target.h1 & (kNumShards - 1));

        int pfd[2];
        assert(::pipe(pfd) == 0);
        pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            ::close(pfd[0]);
            ShmMetaClient child(name, kDefaultStartBlock + 1024, false);
            int rc = pthread_mutex_lock(&child.region()->shards[shard].mu);
            if (rc != 0) _exit(2);
            char sig = 'L';
            if (::write(pfd[1], &sig, 1) != 1) _exit(3);
            ::close(pfd[1]);
            // Hold lock until parent sends SIGKILL.
            for (;;) ::pause();
        }
        ::close(pfd[1]);
        char sig = 0;
        assert(::read(pfd[0], &sig, 1) == 1 && sig == 'L');
        ::close(pfd[0]);

        // Kill the child while it holds shard mutex.
        assert(::kill(pid, SIGKILL) == 0);
        int status = 0;
        assert(::waitpid(pid, &status, 0) == pid);
        assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);

        // Parent must recover via EOWNERDEAD without deadlocking.
        uint32_t nb = 16;
        int64_t lba = -1;
        uint32_t ep = parent.alloc_put_batch(&target, &nb, 1, &lba);
        assert(lba >= static_cast<int64_t>(kDefaultStartBlock));
        uint8_t ok = 1;
        parent.commit_put_batch(&target, &ok, 1, ep);
        int ex = 0;
        parent.exists_batch(&target, 1, &ex);
        assert(ex == 1);
        assert(parent.region()->recovered_dead_locks.load() >= 1);
    }
    cleanup_shm(name);
    std::printf("PASS test_sigkill_shard_lock_recovery\n");
}

static void test_multithread_concurrent_stress() {
    std::string name = unique_shm("mt_stress");
    {
        ShmMetaClient client(name, kDefaultStartBlock + 4096, true);
        constexpr int kThreads = 8;
        constexpr int kIters = 150;
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&client, t]() {
                for (int i = 0; i < kIters; ++i) {
                    std::string s = "mt_t" + std::to_string(t) + "_i" + std::to_string(i);
                    KeyHash128 h = hash_key128(s.data(), s.size());
                    uint32_t nb = 16;
                    int64_t lba = -1;
                    uint32_t ep = client.alloc_put_batch(&h, &nb, 1, &lba);
                    if (lba >= 0) {
                        uint8_t ok = 1;
                        client.commit_put_batch(&h, &ok, 1, ep);
                    }
                    int64_t glba = -1;
                    client.lookup_get_batch(&h, 1, &glba, nullptr);
                    if (glba >= 0) {
                        client.release_get_batch(&h, 1);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        assert(client.region()->pinned_readers_total.load() == 0);
    }
    cleanup_shm(name);
    std::printf("PASS test_multithread_concurrent_stress\n");
}


static void test_multi_disk_independent_lba_and_pin_isolation() {
    std::string base = unique_shm("mdisk");
    {
        // 2 disks, each holds exactly 200 blocks (2 extents of 100 blocks per disk).
        MultiDiskShmMetaClient client(base, kDefaultStartBlock + 200, 2, true);
        std::vector<KeyHash128> d0_keys, d1_keys;
        for (int i = 0; i < 200 && (d0_keys.size() < 4 || d1_keys.size() < 4); ++i) {
            std::string s = "mdisk_key_" + std::to_string(i);
            KeyHash128 h = hash_key128(s.data(), s.size());
            if (select_disk_for_hash(h, 2) == 0 && d0_keys.size() < 4) d0_keys.push_back(h);
            else if (select_disk_for_hash(h, 2) == 1 && d1_keys.size() < 4) d1_keys.push_back(h);
        }
        assert(d0_keys.size() == 4 && d1_keys.size() == 4);

        // Put 2 keys on disk 0 and 2 keys on disk 1 in a single mixed batch.
        KeyHash128 batch1[4] = {d0_keys[0], d1_keys[0], d0_keys[1], d1_keys[1]};
        uint32_t nb[4] = {100, 100, 100, 100};
        uint8_t disks1[4] = {9, 9, 9, 9};
        int64_t lbas1[4] = {-1, -1, -1, -1};
        uint32_t ep1[kMaxDisks]{};
        client.alloc_put_batch(batch1, nb, 4, disks1, lbas1, ep1);
        assert(disks1[0] == 0 && disks1[2] == 0);
        assert(disks1[1] == 1 && disks1[3] == 1);
        // Each disk starts independently at kDefaultStartBlock (no shared LBA space!).
        assert(lbas1[0] == static_cast<int64_t>(kDefaultStartBlock));
        assert(lbas1[1] == static_cast<int64_t>(kDefaultStartBlock));
        assert(lbas1[2] == static_cast<int64_t>(kDefaultStartBlock + 100));
        assert(lbas1[3] == static_cast<int64_t>(kDefaultStartBlock + 100));
        uint8_t ok1[4] = {1, 1, 1, 1};
        client.commit_put_batch(batch1, ok1, 4, ep1);

        // Pin d0_keys[0] on disk 0, leave disk 1 completely unpinned.
        uint8_t gd[1] = {9};
        int64_t glba[1] = {-1};
        uint32_t gnb[1] = {0};
        client.lookup_get_batch(&d0_keys[0], 1, gd, glba, gnb);
        assert(gd[0] == 0 && glba[0] == lbas1[0] && gnb[0] == 100);
        assert(client.disk(0).region()->pinned_readers_total.load() == 1);
        assert(client.disk(1).region()->pinned_readers_total.load() == 0);

        // Insert d0_keys[2] (evicts unpinned d0_keys[1], keeps pinned d0_keys[0])
        // and d1_keys[2] (evicts on disk 1 independently).
        KeyHash128 batch2[2] = {d0_keys[2], d1_keys[2]};
        uint32_t nb2[2] = {100, 100};
        uint8_t disks2[2] = {9, 9};
        int64_t lbas2[2] = {-1, -1};
        uint32_t ep2[kMaxDisks]{};
        client.alloc_put_batch(batch2, nb2, 2, disks2, lbas2, ep2);
        assert(disks2[0] == 0 && lbas2[0] == lbas1[2]);
        assert(disks2[1] == 1 && lbas2[1] >= static_cast<int64_t>(kDefaultStartBlock));
        uint8_t ok2[2] = {1, 1};
        client.commit_put_batch(batch2, ok2, 2, ep2);

        int ex[4] = {0, 0, 0, 0};
        KeyHash128 check[4] = {d0_keys[0], d0_keys[1], d0_keys[2], d1_keys[2]};
        client.exists_batch(check, 4, ex);
        assert(ex[0] == 1 && ex[1] == 0 && ex[2] == 1 && ex[3] == 1);

        client.release_get_batch(&d0_keys[0], 1);
        assert(client.disk(0).region()->pinned_readers_total.load() == 0);
    }
    cleanup_shm(base + "_d0");
    cleanup_shm(base + "_d1");
    std::printf("PASS test_multi_disk_independent_lba_and_pin_isolation\n");
}

int main() {
    test_basic_lifecycle_and_pin_unpin();
    test_eviction_skips_pinned_active_readers();
    test_sigkill_shard_lock_recovery();
    test_multithread_concurrent_stress();
    test_multi_disk_independent_lba_and_pin_isolation();
    std::printf("ALL 5 SHM METADATA TESTS PASSED!\n");
    return 0;
}

// One pool per compiled callable. The Python model lock serializes submissions.
// The calling thread owns partition zero and joins the workers at each kernel
// boundary before any of the graph's temporary buffers can be reused.
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

class MosaicPool {
    // The generated MosaicScratch fits the largest convolution panel in the graph.
    std::unique_ptr<MosaicScratch[]> storage;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    std::function<void(int64_t)> job;
    uint64_t generation = 0;
    int64_t pending = 0;
    bool stopping = false;

    void worker(int64_t id) {
        uint64_t observed = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != observed; });
            if (stopping) return;
            observed = generation;
            lock.unlock();
            job(id);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }

public:
    int64_t size() const { return 1 + static_cast<int64_t>(workers.size()); }

    // Start after construction so a failed thread creation can be unwound
    // by the destructor, including all workers already waiting on ready.
    void start(int count, bool allocate_scratch = true) {
        if (allocate_scratch) storage.reset(new MosaicScratch[count]);
        for (int i = 1; i < count; ++i)
            workers.emplace_back([this, i] { worker(i); });
    }

    ~MosaicPool() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : workers) thread.join();
    }

    template <class Function>
    void dispatch_ranges(int64_t count, const Function& fn) {
        const int64_t active = std::min(count, size());
        if (active <= 1) {
            if (count > 0) fn(0, count, 0);
            return;
        }
        std::unique_lock lock(mutex);
        auto partition = [&](int64_t id) {
            if (id >= active) return;
            const int64_t width = count / active, extra = count % active;
            const int64_t begin = id * width + std::min(id, extra);
            fn(begin, begin + width + (id < extra), id);
        };
        // The completion barrier keeps this stack object alive for every worker.
        job = std::cref(partition);
        pending = size() - 1;
        ++generation;
        lock.unlock();
        ready.notify_all();
        partition(0);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
        job = nullptr;
    }

    template <class Function>
    void dispatch(int64_t count, const Function& fn) {
        dispatch_ranges(count, [&](int64_t begin, int64_t end, int64_t id) {
            fn(begin, end, storage[id]);
        });
    }
};

template <class Function>
static void mosaic_parallel_for(MosaicPool* pool, int64_t count, const Function& fn) {
    pool->dispatch(count, fn);
}

extern "C" MosaicPool* mosaic_create_pool(int count) noexcept {
    try {
        auto pool = std::make_unique<MosaicPool>();
        pool->start(count);
        return pool.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void mosaic_destroy_pool(MosaicPool* pool) {
    delete pool;
}

#include "workers.h"
#include "abi.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <future>
#include <list>
#include <thread>

#ifdef __linux__
#include <sched.h>
#endif

namespace difo {
namespace {
int available_workers() {
#ifdef __linux__
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0 && CPU_COUNT(&affinity))
        return CPU_COUNT(&affinity);
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

thread_local int configured_workers = 1;

using Task = std::packaged_task<void()>;

class Pool {
    struct Worker {
        std::thread thread;
        bool finished = false;
    };

    std::mutex mutex;
    std::condition_variable ready;
    std::list<Task> queue;
    std::list<Worker> workers;
    bool stopping = false;

    void worker(Worker& self) {
        for (;;) {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!ready.wait_for(lock, std::chrono::seconds(1), [&] { return stopping || !queue.empty(); })) {
                    self.finished = true;
                    return;
                }
                if (stopping && queue.empty()) return;
                task = std::move(queue.front());
                queue.pop_front();
            }
            task();
        }
    }

public:
    ~Pool() {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& worker : workers) worker.thread.join();
    }

    void submit(std::list<Task>& tasks) {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            workers.remove_if([](Worker& worker) {
                if (!worker.finished) return false;
                worker.thread.join();
                return true;
            });
            while (workers.size() < tasks.size()) {
                auto slot = workers.emplace(workers.end());
                try {
                    slot->thread = std::thread([this, slot] { worker(*slot); });
                } catch (...) {
                    workers.erase(slot);
                    throw;
                }
            }
            queue.splice(queue.end(), tasks);
        }
        ready.notify_all();
    }
};
}

extern "C" DIFO_EXPORT void difo_set_worker_limit(int count) {
    configured_workers = count;
}

int batch_workers(int batch) {
    if (batch < 2) return batch;
    return std::min({configured_workers, batch, available_workers()});
}

void run_workers(int count, const std::function<void(int)>& work) {
    if (count == 1) {
        work(0);
        return;
    }
    static Pool pool;
    std::list<Task> tasks;
    std::vector<std::future<void>> completions;
    for (int i = 1; i < count; ++i)
        completions.push_back(tasks.emplace_back([&, i] { work(i); }).get_future());
    pool.submit(tasks);

    std::exception_ptr error;
    try {
        work(0);
    } catch (...) {
        error = std::current_exception();
    }
    for (auto& completion : completions) {
        try {
            completion.get();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}
}

#include "workers.h"

#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <list>
#include <stdexcept>
#include <string_view>
#include <thread>

#ifdef __linux__
#include <sched.h>
#endif

namespace dff {
namespace {
int available_workers() {
#ifdef __linux__
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0 && CPU_COUNT(&affinity))
        return CPU_COUNT(&affinity);
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

int worker_limit() {
    if (const char* setting = std::getenv("DIFFEROMETOR_FAST_NATIVE_THREADS")) {
        const std::string_view text(setting);
        int cap = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, cap);
        if (result.ec != std::errc{} || result.ptr != end || cap < 1)
            throw std::invalid_argument("DIFFEROMETOR_FAST_NATIVE_THREADS must be a positive integer");
        return cap;
    }
    if (const char* setting = std::getenv("XLA_FLAGS")) {
        const std::string_view flags(setting);
        if (flags.find("--xla_cpu_multi_thread_eigen=false") != flags.npos) return 1;
    }
    return available_workers();
}

using Task = std::packaged_task<void()>;

class Pool {
    std::mutex mutex;
    std::condition_variable ready;
    std::list<Task> queue;
    std::vector<std::thread> workers;
    bool stopping = false;

    void worker() {
        for (;;) {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stopping || !queue.empty(); });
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
        for (auto& worker : workers) worker.join();
    }

    void submit(std::list<Task>& tasks) {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            while (workers.size() < tasks.size()) workers.emplace_back([this] { worker(); });
            queue.splice(queue.end(), tasks);
        }
        ready.notify_all();
    }
};
}

int batch_workers(int batch) {
    if (batch < 2) return batch;
    static const int cap = worker_limit();
    return std::min({cap, batch, available_workers()});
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

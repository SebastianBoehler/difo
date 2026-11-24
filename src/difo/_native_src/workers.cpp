#include "workers.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <list>
#include <stdexcept>
#include <string_view>
#include <thread>

#ifdef __linux__
#include <sched.h>
#include <fstream>
#include <set>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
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

int physical_workers() {
#ifdef __linux__
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
        std::set<std::string> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &affinity)) continue;
            std::ifstream topology("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string siblings;
            if (!(topology >> siblings)) return available_workers();
            cores.insert(std::move(siblings));
        }
        if (!cores.empty()) return static_cast<int>(cores.size());
    }
#elif defined(__APPLE__)
    int cores = 0;
    std::size_t size = sizeof(cores);
#if defined(__aarch64__)
    // Sparse solves have uneven costs and share the memory subsystem. Use
    // the performance cores by default on heterogeneous Apple Silicon.
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nullptr, 0) == 0 && cores > 0)
        return cores;
    size = sizeof(cores);
#endif
    if (sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 && cores > 0) return cores;
#endif
    return available_workers();
}

int parse_workers(std::string_view text) {
    if (text.empty()) return 0;
    int cap = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, cap);
    return result.ec == std::errc{} && result.ptr == end && cap > 0 ? cap : 0;
}

int worker_limit() {
    if (const char* setting = std::getenv("DIFO_NATIVE_THREADS")) {
        const int cap = parse_workers(setting);
        if (cap == 0)
            throw std::invalid_argument("DIFO_NATIVE_THREADS must be a positive integer");
        return cap;
    }
    if (const char* setting = std::getenv("XLA_FLAGS")) {
        const std::string_view flags(setting);
        if (flags.find("--xla_cpu_multi_thread_eigen=false") != flags.npos) return 1;
    }
    int cap = physical_workers();
    if (const char* setting = std::getenv("OMP_NUM_THREADS")) {
        const std::string_view text(setting);
        auto first = text.substr(0, text.find(','));
        const auto start = first.find_first_not_of(" \t");
        if (start != first.npos) {
            first = first.substr(start, first.find_last_not_of(" \t") - start + 1);
            if (int specified = parse_workers(first)) cap = std::min(cap, specified);
        }
    }
    return cap;
}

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

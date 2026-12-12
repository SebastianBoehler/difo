#pragma once

#include <atomic>
#include <cstddef>
#include <functional>

namespace difo {
// Independent designs can finish at different times on mixed-speed cores.
// Workers own their scratch space and write only the outputs of the row they claim.
class BatchRows {
    std::atomic<std::size_t> next{0};

public:
    std::size_t claim() { return next.fetch_add(1, std::memory_order_relaxed); }
};

int batch_workers(int batch);
void run_workers(int count, const std::function<void(int)>& work);
}

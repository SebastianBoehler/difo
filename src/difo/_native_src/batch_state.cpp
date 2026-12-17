#include "model.h"

#include <cstring>
#include <utility>

namespace difo {
namespace {
template <class... Vectors>
std::size_t bytes(const Vectors&... vectors) {
    return (0 + ... + (vectors.capacity() * sizeof(typename Vectors::value_type)));
}

std::size_t factor_bytes(const SparseLU::Factor& f) {
    const auto& dense = f.dense;
    return bytes(f.original, f.values, f.inverse_diagonal, dense.order, dense.offsets, dense.upper,
                 dense.off_diagonal, dense.diagonal);
}
}

bool Model::State::matches(const Cx* p, Int size, bool cx) const {
    return valid && cx == complex && std::memcmp(p, key.data(), size * sizeof(Cx)) == 0;
}

std::size_t Model::State::bytes() const {
    std::size_t total = difo::bytes(carriers, signals, key, phased_selectors, phase_values, signal_const, noise_const);
    for (const auto& car : carriers) total += difo::bytes(car.p, car.solution, car.selectors) + factor_bytes(car.factor);
    for (const auto& sig : signals)
        total += difo::bytes(sig.pre, sig.solution, sig.mvals, sig.weights, sig.noise) + factor_bytes(sig.factor);
    return total;
}

std::mutex Model::cache_mutex;
Model::CachedBatch Model::recent_batch;

Model::~Model() {
    CachedBatch retired;
    const std::lock_guard<std::mutex> lock(cache_mutex);
    if (recent_batch.owner == this) retired = std::exchange(recent_batch, {});
}

Model::CachedBatch Model::take_cached_batch(int batch, int workers) const {
    CachedBatch cache;
    {
        const std::lock_guard<std::mutex> lock(cache_mutex);
        if (recent_batch.owner == this) cache = std::exchange(recent_batch, {});
    }
    if (cache.batch != batch || cache.slices.size() != static_cast<std::size_t>(workers))
        cache.slices.clear();
    cache.owner = this;
    cache.batch = batch;
    cache.lanes.resize(workers > 1 ? workers : 0);
    return cache;
}

void Model::store_cached_batch(CachedBatch cache) {
    const std::lock_guard<std::mutex> lock(cache_mutex);
    std::swap(cache, recent_batch);
}
}

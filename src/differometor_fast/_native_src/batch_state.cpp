#include "model.h"

#include <cstring>
#include <utility>

namespace dff {
namespace {
template <class... Vectors>
std::size_t bytes(const Vectors&... vectors) {
    return (0 + ... + (vectors.capacity() * sizeof(typename Vectors::value_type)));
}

std::size_t factor_bytes(const DenseLU& f) {
    return bytes(f.values, f.order, f.offsets, f.off_diagonal, f.diagonal);
}
}

bool Model::State::matches(const Cx* p, Int size, bool cx) const {
    return valid && cx == complex && std::memcmp(p, key.data(), size * sizeof(Cx)) == 0;
}

std::size_t Model::State::bytes() const {
    std::size_t total = dff::bytes(carriers, signals, key, phased_selectors, phase_values, signal_const, noise_const);
    for (const auto& c : carriers) total += dff::bytes(c.p, c.values, c.solution, c.selectors) + factor_bytes(c.lu);
    for (const auto& s : signals) {
        const auto& f = s.factor;
        total += dff::bytes(s.pre, s.solution, s.mvals, s.weights, s.covariance,
                            s.noise, f.original, f.values, f.inverse_diagonal) + factor_bytes(f.dense);
    }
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

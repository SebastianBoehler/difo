#include "model.h"
#include "workers.h"

#include <algorithm>
#include <utility>

namespace difo {
namespace {
// Keep only the most recent batch, with an equal memory allowance per worker.
constexpr std::size_t cache_budget = 128 * 1024 * 1024;
constexpr std::size_t sweep_budget = 32 * 1024 * 1024;
constexpr std::size_t sweep_work_per_worker = 256 * 1024;
}

void Model::forward(int batch, bool cx, const Cx* p, Cx* carrier, Cx* signal, double* noise,
                    bool retain, bool bounded) {
    const std::lock_guard<std::mutex> lock(mutex);
    stat_forward.fetch_add(1, std::memory_order_relaxed);
    const auto sweep_size = sweep_state_bytes();
    if (batch == 1) {
        // Small sweeps take less CPU time in one lane. Each extra lane pays
        // for dispatch and a private copy of the entry tapes.
        const auto work = sweep_size / sweep_work_per_worker;
        // Forward rows are independent. Gradient sweeps keep their reduction order.
        const int lanes = std::clamp(sweep_rows / 20, 1, 5);
        const int workers = bounded && !retain && work > 1
            ? batch_workers(static_cast<int>(std::min<std::size_t>(lanes, work))) : 1;
        stat_last_workers.store(workers, std::memory_order_relaxed);
        if (bounded && (sweep_size > sweep_budget || workers > 1)) {
            stream_single(p, cx, carrier, signal, noise, workers);
        } else {
            run(single.state, single.scratch, p, cx);
            copy_outputs(single.state, carrier, signal, noise);
        }
        return;
    }
    const int workers = batch_workers(batch);
    if (!workers) return;
    stat_last_workers.store(workers, std::memory_order_relaxed);
    const bool streaming = bounded && sweep_size > sweep_budget / workers;
    auto cache = retain || workers > 1 ? take_cached_batch(batch, workers) : CachedBatch{};
    if (retain && !streaming) cache.slices.resize(workers);
    BatchRows rows;
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : cache.lanes[index];
        // Retained slices must keep the same partition as backward().
        const std::size_t start = retain ? std::size_t(batch) * index / workers : 0;
        const std::size_t end = retain ? std::size_t(batch) * (index + 1) / workers : batch;
        auto* slice = retain && !streaming ? &cache.slices[index] : nullptr;
        auto budget = (bounded ? sweep_budget : cache_budget) / workers;
        for (auto i = retain ? start : rows.claim(); i < end; i = retain ? i + 1 : rows.claim()) {
            if (streaming) {
                stream(lane, p + i * np, cx, carrier + i * nc * nc_rows,
                       signal + i * ns * sweep_rows, noise + i * nd * sweep_rows, 0, sweep_rows);
                continue;
            }
            const auto offset = i - start;
            const bool reuse = slice && offset < slice->size();
            auto& state = reuse ? (*slice)[offset] : lane.state;
            run(state, lane.scratch, p + i * np, cx);
            copy_outputs(state, carrier + i * nc * nc_rows,
                         signal + i * ns * sweep_rows, noise + i * nd * sweep_rows);
            if (slice) {
                const auto size = sizeof(State) + state.bytes();
                if (size > budget) {
                    slice->resize(offset);
                    slice = nullptr;
                } else {
                    budget -= size;
                    if (!reuse) slice->push_back(std::exchange(lane.state, {}));
                }
            }
        }
    });
    if (cache.owner) store_cached_batch(std::move(cache));
}

void Model::backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                     const double* ct_noise, Cx* gradient, bool bounded) {
    const std::lock_guard<std::mutex> lock(mutex);
    stat_backward.fetch_add(1, std::memory_order_relaxed);
    const auto sweep_size = sweep_state_bytes();
    if (batch == 1) {
        stat_last_workers.store(1, std::memory_order_relaxed);
        if (bounded && sweep_size > sweep_budget) {
            reverse_stream(single, p, ct_c, ct_sig, ct_noise, gradient, cx);
        } else {
            run(single.state, single.scratch, p, cx);
            reverse(single.state, single.scratch, ct_c, ct_sig, ct_noise, gradient, cx);
        }
        return;
    }
    const int workers = batch_workers(batch);
    if (!workers) return;
    stat_last_workers.store(workers, std::memory_order_relaxed);
    const bool streaming = bounded && sweep_size > sweep_budget / workers;
    auto cache = take_cached_batch(batch, workers);
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : cache.lanes[index];
        const std::size_t start = std::size_t(batch) * index / workers;
        const std::size_t end = std::size_t(batch) * (index + 1) / workers;
        const auto* slice = cache.slices.empty() ? nullptr : &cache.slices[index];
        for (std::size_t i = end; i-- > start;) {
            const auto offset = i - start;
            const auto* params = p + i * np;
            if (streaming) {
                reverse_stream(lane, params, ct_c + i * nc * nc_rows, ct_sig + i * ns * sweep_rows,
                               ct_noise + i * nd * sweep_rows, gradient + i * np, cx);
                continue;
            }
            const State* state = slice && offset < slice->size() ? &(*slice)[offset] : &lane.state;
            // XLA may reorder, omit or interleave the callbacks. Reuse is always keyed
            // by the complete parameter row, independent of execution order.
            if (!state->complete || !state->matches(params, np, cx)) {
                run(lane.state, lane.scratch, params, cx);
                state = &lane.state;
            }
            reverse(*state, lane.scratch, ct_c + i * nc * nc_rows, ct_sig + i * ns * sweep_rows,
                    ct_noise + i * nd * sweep_rows, gradient + i * np, cx);
        }
    });
    if (workers > 1 || !cache.slices.empty()) store_cached_batch(std::move(cache));
}
}

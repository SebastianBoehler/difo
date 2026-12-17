#include "model.h"
#include "workers.h"

#include <algorithm>
#include <utility>

namespace difo {
void Model::stream(Lane& lane, const Cx* p, bool cx, Cx* carrier, Cx* signal, double* noise,
                   Int start, Int end) const {
    auto& [state, w] = lane;
    prepare(state, p);
    state.carriers.resize(1);
    state.signals.resize(1);
    auto& c = state.carriers[0];
    for (Int row = start; row < end; ++row) {
        if (row == start || nc_rows > 1) {
            const Int cidx = nc_rows == 1 ? 0 : row;
            run_carrier(state, w, c, p, cidx, cx);
            if (row == 0 || nc_rows > 1) copy_carrier(c, cidx, carrier);
        }
        if (row == start) prepare_entries(state, w, c, cx);
        run_signal(state, w, state.signals[0], c, row, cx);
        copy_signal(state.signals[0], row, signal, noise);
    }
}

int Model::sweep_workers() const {
    // Gradient sweeps amortize dispatch, but share bandwidth and repeat the
    // carrier and invariant entry work on each worker.
    return batch_workers(std::clamp(sweep_rows / 32, 1, 4));
}

void Model::stream_single(const Cx* p, bool cx, Cx* carrier, Cx* signal, double* noise, int workers) {
    auto& lane = single;
    if (!lane.state.complete && lane.state.matches(p, np, cx)) {
        std::copy(streamed_carrier_output.begin(), streamed_carrier_output.end(), carrier);
        std::copy(streamed_signal_output.begin(), streamed_signal_output.end(), signal);
        std::copy(streamed_noise_output.begin(), streamed_noise_output.end(), noise);
        return;
    }
    lane.state.valid = false;
    lane.state.complete = false;
    if (workers == 1) {
        stream(lane, p, cx, carrier, signal, noise, 0, sweep_rows);
    } else {
        auto cache = take_cached_batch(1, workers);
        if (share_entries) {
            prepare_stream(lane, p, cx, 0);
            copy_carrier(lane.state.carriers[0], 0, carrier);
        }
        run_workers(workers, [&](int index) {
            const Int start = std::int64_t(sweep_rows) * index / workers;
            const Int end = std::int64_t(sweep_rows) * (index + 1) / workers;
            auto& worker = cache.lanes[index];
            if (!share_entries) {
                stream(worker, p, cx, carrier, signal, noise, start, end);
                return;
            }
            // Share the read-only carrier. Only the moving tape slots are worker-local.
            auto& w = worker.scratch;
            w.parameters = lane.scratch.parameters;
            w.signal_parts.values = lane.scratch.signal_parts.values;
            w.noise_parts.values = lane.scratch.noise_parts.values;
            for (Int row = start; row < end; ++row) {
                run_signal(lane.state, w, w.streamed_signal, lane.state.carriers.front(), row, cx);
                copy_signal(w.streamed_signal, row, signal, noise);
            }
        });
        store_cached_batch(std::move(cache));
    }
    streamed_carrier_output.assign(carrier, carrier + std::size_t(nc) * nc_rows);
    streamed_signal_output.assign(signal, signal + std::size_t(ns) * sweep_rows);
    streamed_noise_output.assign(noise, noise + std::size_t(nd) * sweep_rows);
    lane.state.key.assign(p, p + np);
    lane.state.complex = cx;
    lane.state.valid = true;
}
}

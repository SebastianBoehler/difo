#include "model.h"
#include "workers.h"

namespace dff {
void Model::forward(int batch, bool cx, const Cx* p, Cx* carrier, Cx* signal, double* noise) {
    const std::lock_guard<std::mutex> lock(mutex);
    const int workers = batch_workers(batch);
    if (!workers) return;
    if (workers > 1) lanes.resize(workers);
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : lanes[index];
        const std::size_t start = std::size_t(batch) * index / workers;
        const std::size_t end = std::size_t(batch) * (index + 1) / workers;
        for (std::size_t i = start; i < end; ++i) {
            run(lane.state, lane.scratch, p + i * np, cx);
            copy_outputs(lane.state, carrier + i * nc * nc_rows,
                         signal + i * ns * sweep_rows, noise + i * nd * sweep_rows);
        }
    });
}

void Model::backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                     const double* ct_noise, Cx* gradient) {
    const std::lock_guard<std::mutex> lock(mutex);
    const int workers = batch_workers(batch);
    if (!workers) return;
    if (workers > 1) lanes.resize(workers);
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : lanes[index];
        const std::size_t start = std::size_t(batch) * index / workers;
        const std::size_t end = std::size_t(batch) * (index + 1) / workers;
        // Each worker starts with the design it just factored in forward.
        for (std::size_t i = end; i-- > start;) {
            run(lane.state, lane.scratch, p + i * np, cx);
            reverse(lane.state, lane.scratch, ct_c + i * nc * nc_rows, ct_sig + i * ns * sweep_rows,
                    ct_noise + i * nd * sweep_rows, gradient + i * np, cx);
        }
    });
}
}

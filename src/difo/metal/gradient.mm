#import <Foundation/Foundation.h>
#include "solver.h"
#include <memory>

namespace difo {
void MetalSweep::forward(int batch, const Cx* p, Cx* carrier, Cx* signal, double* noise, bool retain) {
    gpu_seconds = 0;
    dispatches = 0;
    retained = false;
    prepare(batch, p, retain);
    refine(false);
    parallel(batch, [&](int i) {
        auto& state = states[i];
        m.copy_carrier(state.carriers[0], 0, carrier + i * m.nc);
        for (int j = 0; j < m.ns_rows; ++j) {
            auto& st = state.signals[j];
            const int id = i * m.ns_rows + j;
            st.solution.swap(systems[id].x);
            st.noise.resize(1);
            if (quantum) {
                st.weights.swap(systems[shape.count + id].x);
                st.noise[0] = std::sqrt(2 * m.noise_scale * m.m.quadratic(st.mvals, st.weights.data()));
            }
            noise[id] = st.noise[0];
            for (size_t k = 0; k < ports.size(); ++k)
                signal[(i * ports.size() + k) * m.ns_rows + j] = st.solution[ports[k]];
        }
    });
    retained = retain;
}

void MetalSweep::backward(int batch, const Cx* carrier, const Cx* signal, const double* noise, Cx* gradient) {
    if (!retained || states.size() != size_t(batch)) throw std::invalid_argument("Missing forward state");
    retained = false;
    const int rows = m.ns_rows;
    parallel(batch, [&](int i) {
        Vec work(m.ns);
        for (int j = 0; j < rows; ++j) {
            const int id = i * rows + j;
            auto& st = states[i].signals[j];
            auto& rhs = systems[quantum ? shape.count + id : id].rhs;
            std::fill(rhs.begin(), rhs.end(), Cx{});
            for (size_t k = 0; k < ports.size(); ++k)
                rhs[ports[k]] += signal[(i * ports.size() + k) * rows + j];
            if (quantum) {
                const double scale = st.noise[0] > 0 ? noise[id] * m.noise_scale / st.noise[0] : 0;
                m.noise_rhs(st, st.weights.data(), scale, systems[id].rhs.data(), work.data());
            }
        }
    });
    refine(true);
    parallel(batch, [&](int i) {
        thread_local Model::Workspace w;
        std::vector<Model::AdjointSolutions> solved(rows);
        for (int j = 0; j < rows; ++j) {
            const int id = i * rows + j;
            solved[j] = {systems[quantum ? shape.count + id : id].x.data(),
                         quantum ? systems[id].x.data() : nullptr, &systems[id].tape, &spans};
        }
        m.reverse(states[i], w, carrier + i * m.nc, nullptr, noise + i * rows, gradient + i * m.np, true,
                  nullptr, nullptr, solved.data());
    });
}
} // namespace difo

using namespace difo;
static thread_local std::string failure;
extern "C" const char* precise_create(Model* model, const char* source, bool noise, const int* ports,
                                      int count, MetalSweep** result) {
    @autoreleasepool {
        try {
            auto sweep = std::make_unique<MetalSweep>(*model, source, noise, ports, count);
            *result = sweep.release();
            return nullptr;
        } catch (const std::exception& e) {
            failure = e.what();
            return failure.c_str();
        }
    }
}
extern "C" const char* precise_replica(const MetalSweep* source, MetalSweep** result) {
    @autoreleasepool {
        try {
            *result = new MetalSweep(*source);
            return nullptr;
        } catch (const std::exception& e) {
            failure = e.what();
            return failure.c_str();
        }
    }
}
extern "C" void precise_destroy(MetalSweep* sweep) { delete sweep; }
extern "C" const char* precise_batch(MetalSweep* sweep, int batch, Cx* p, Cx* carrier, Cx* signal,
                                     double* noise, bool reverse, bool retain, double* stats) {
    @autoreleasepool {
        try {
            if (reverse)
                sweep->backward(batch, carrier, signal, noise, p);
            else
                sweep->forward(batch, p, carrier, signal, noise, retain);
            stats[0] = sweep->gpu_seconds;
            stats[1] = sweep->dispatches;
            return nullptr;
        } catch (const std::exception& e) {
            failure = e.what();
            return failure.c_str();
        }
    }
}

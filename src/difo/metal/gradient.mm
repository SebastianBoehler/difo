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
        for (int r = 0; r < m.nc_rows; ++r)
            m.copy_carrier(state.carriers[r], r, carrier + i * m.nc * m.nc_rows);
        for (int j = 0; j < m.sweep_rows; ++j) {
            auto& st = state.signals[j];
            const int id = i * m.sweep_rows + j;
            st.solution.swap(systems[id].x);
            st.noise.resize(m.nd);
            if (detectors > 1) st.weights.resize(detectors * m.ns);
            for (int d = 0; d < detectors; ++d) {
                auto& weights = systems[(d + 1) * shape.count + id].x;
                if (detectors == 1) st.weights.swap(weights);
                else std::copy_n(weights.data(), m.ns, st.weights.data() + d * m.ns);
                double power = m.m.quadratic(st.mvals, st.weights.data() + d * m.ns);
                st.noise[d] = std::sqrt(2 * m.noise_scale * power);
            }
            for (int d = 0; d < m.nd; ++d)
                noise[(i * m.nd + d) * m.sweep_rows + j] = st.noise[d];
            for (size_t k = 0; k < ports.size(); ++k)
                signal[(i * ports.size() + k) * m.sweep_rows + j] = st.solution[ports[k]];
        }
    });
    retained = retain;
}

void MetalSweep::backward(int batch, const Cx* carrier, const Cx* signal, const double* noise, Cx* gradient) {
    if (!retained || states.size() != size_t(batch)) throw std::invalid_argument("Missing forward state");
    retained = false;
    const int rows = m.sweep_rows;
    parallel(batch, [&](int i) {
        Vec work(m.ns);
        for (int j = 0; j < rows; ++j) {
            const int id = i * rows + j;
            auto& st = states[i].signals[j];
            auto& rhs = systems[detectors * shape.count + id].rhs;
            std::fill(rhs.begin(), rhs.end(), Cx{});
            for (size_t k = 0; k < ports.size(); ++k)
                rhs[ports[k]] += signal[(i * ports.size() + k) * rows + j];
            for (int d = 0; d < detectors; ++d) {
                const double ct = noise[(i * m.nd + d) * rows + j];
                const double scale = st.noise[d] > 0 ? ct * m.noise_scale / st.noise[d] : 0;
                m.noise_rhs(st, st.weights.data() + d * m.ns, scale,
                            systems[d * shape.count + id].rhs.data(), work.data());
            }
        }
    });
    refine(true);
    parallel(batch, [&](int i) {
        thread_local Model::Workspace w;
        std::vector<Model::AdjointSolutions> solved(rows);
        std::vector<const Cx*> multiple(detectors > 1 ? rows * detectors : 0);
        for (int j = 0; j < rows; ++j) {
            const int id = i * rows + j;
            solved[j] = {systems[detectors * shape.count + id].x.data(),
                         detectors ? systems[id].x.data() : nullptr, &systems[id].tape, &spans};
            if (detectors > 1) {
                auto first = multiple.data() + j * detectors;
                for (int d = 0; d < detectors; ++d) first[d] = systems[d * shape.count + id].x.data();
                solved[j].detector_solutions = first;
            }
        }
        m.reverse(states[i], w, carrier + i * m.nc * m.nc_rows, nullptr,
                  noise + i * m.nd * rows, gradient + i * m.np, true,
                  nullptr, nullptr, solved.data());
    });
}
} // namespace difo

using namespace difo;
static thread_local std::string failure;
extern "C" int difo_metal_abi_version() { return 2; }
extern "C" const char* difo_metal_device_name() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return nullptr;
        static const std::string name(device.name.UTF8String);
        return name.c_str();
    }
}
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

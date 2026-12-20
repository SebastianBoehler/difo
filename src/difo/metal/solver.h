#pragma once
#import <Metal/Metal.h>
#include "model.h"
#include "workers.h"
#include <algorithm>
#include <stdexcept>

namespace difo {
struct Split {
    float r, i, dr, di;
    static Split pack(Cx x) {
        float a = x.real(), b = x.imag();
        return {a, b, float(x.real() - a), float(x.imag() - b)};
    }
    Cx unpack() const { return {double(r) + dr, double(i) + di}; }
};

struct MetalSweep {
    struct Op {
        uint16_t dst, src, other, kind;
    };
    struct Range {
        uint32_t direct, transposed, end;
    } initial{};
    struct Shape {
        uint32_t n, count, slots;
        Range range;
        uint32_t direct_count;
    } shape{};
    struct System {
        Vec rhs, low, x, tape;
    };
    const Model& m;
    const int detectors;
    bool swept_noise = false;
    std::vector<int> ports, rhs_indices[2];
    std::vector<std::pair<Int, Int>> spans;
    std::size_t saved = 0;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> factor_pipeline, solve_pipeline;
    id<MTLBuffer> plan, lu, vectors, converged;
    std::vector<Model::State> states;
    std::vector<System> systems;
    bool retained = false;
    int capacity = 0;
    double gpu_seconds = 0;
    unsigned dispatches = 0;

    MetalSweep(Model& model, const char* source, bool noise, const int* inputs, int count);
    explicit MetalSweep(const MetalSweep& source);
    id<MTLCommandBuffer> submit(int mode, bool first = false);
    void finish(id<MTLCommandBuffer> cmd);
    static std::vector<Int> reverse_inputs(const Entries& entries, const std::vector<Program>& programs);
    void prepare(int batch, const Cx* p, bool retain);
    void assemble(int design, Model::Workspace& w, int start, int end, bool retain);
    void refine(bool reverse);
    void forward(int batch, const Cx* p, Cx* carrier, Cx* signal, double* noise, bool retain);
    void backward(int batch, const Cx* carrier, const Cx* signal, const double* noise, Cx* gradient);

    template <class F> void parallel(int count, F fn) {
        const int workers = batch_workers(count);
        // A whole design is expensive. Claim cheaper frequency rows in groups
        // to amortize synchronization and balance the three concurrent sweeps.
        BatchRows rows;
        const int stride = count >= m.sweep_rows ? 8 : 1;
        run_workers(workers, [&](int) {
            for (;;) {
                const int start = int(rows.claim()) * stride;
                if (start >= count) return;
                for (int i = start; i < std::min(count, start + stride); ++i)
                    fn(i);
            }
        });
    }
};
} // namespace difo

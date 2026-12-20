#import <Foundation/Foundation.h>
#include "solver.h"

namespace difo {
MetalSweep::MetalSweep(Model& model, const char* source, bool noise, const int* inputs, int count)
    : m(model), detectors(noise ? m.nd : 0), ports(inputs, inputs + count) {
    if (!queue) throw std::runtime_error("Metal device or queue unavailable");
    for (int port : ports)
        if (port < 0 || port >= m.ns) throw std::invalid_argument("Invalid signal port");
    for (const auto& entry : m.noise_entries.evaluations)
        swept_noise |= entry.swept;
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
    else throw std::runtime_error("Metal requires macOS 15 or newer");
    auto lib = [device newLibraryWithSource:@(source) options:options error:&error];
    if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
    auto compile = [&](NSString* name) {
        auto fn = [lib newFunctionWithName:name];
        if (!fn) throw std::runtime_error("Missing Metal kernel");
        NSError* err = nil;
        auto pipeline = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
        return pipeline;
    };
    factor_pipeline = compile(@"factor");
    solve_pipeline = compile(@"solve");

    model.signal_entries.arrange_columns(m.programs);
    // Copy consecutive saved operands as one range in both directions.
    for (Int slot : reverse_inputs(m.signal_entries, m.programs)) {
        if (spans.empty() || spans.back().first + spans.back().second != slot)
            spans.emplace_back(slot, 0);
        ++spans.back().second;
        ++saved;
    }
    const auto& a = m.signal_lu;
    if (a.slots > UINT16_MAX) throw std::invalid_argument("Metal LU exceeds 16-bit slot indices");
    auto steps = a.steps;
    // Expand the small dense tail into static pivots. A failed pivot or
    // unconverged correction rejects the result before readout.
    const int width = a.n - a.root;
    auto slot = [&](int i, int j) { return a.root_slots[(i - a.root) * width + j - a.root]; };
    for (int k = a.root; k < a.n; ++k) {
        auto& step = steps.emplace_back();
        step.diag = slot(k, k);
        for (int i = k + 1; i < a.n; ++i) {
            step.lower.push_back({i, slot(i, k)});
            step.upper.push_back({i, slot(k, i)});
            for (int j = k + 1; j < a.n; ++j)
                step.updates.push_back({slot(i, j), slot(i, k), slot(k, j)});
        }
    }

    std::vector<Op> ops;
    // Schedule independent updates in waves. Each pivot reads final coefficients,
    // and updates of the same destination keep their original arithmetic order.
    std::vector<std::vector<Op>> levels;
    std::vector<int> ready(a.slots);
    auto emit = [&](int d, int s, int t, int kind) {
        int level = std::max(ready[d], ready[t]);
        if (kind < 3) level = std::max(level, ready[s]);
        if (levels.size() <= size_t(level)) levels.resize(level + 1);
        levels[level].push_back({uint16_t(d), uint16_t(s), uint16_t(t), uint16_t(kind)});
        ready[d] = level + 1;
    };
    auto flush = [&] {
        for (auto& level : levels) {
            ops.push_back({uint16_t(level.size()), 0, 0, 0});
            ops.insert(ops.end(), level.begin(), level.end());
        }
        levels.clear();
        std::fill(ready.begin(), ready.end(), 0);
    };
    // Skip division only for a proven constant unit pivot.
    std::vector<bool> changed(a.slots, true), dynamic(m.signal_base.size());
    for (auto binding : m.signal_entries.bindings)
        dynamic[binding.slot] = true;
    for (size_t i = 0; i < m.placements.size(); i += 2)
        dynamic[m.placements[i]] = true;
    for (size_t i = 0; i < a.source_slots.size(); ++i) {
        const auto [r, c] = m.s.entries[i];
        const auto slot = m.signal_matrix[i];
        // Only component outputs and carrier placements consume matrix cotangents.
        if (dynamic[slot])
            model.active_coefficients.push_back({r, c, slot, bool(m.signal_conj[slot])});
        if (r == c && !dynamic[slot] && m.signal_base[slot] == Cx(1)) changed[a.source_slots[i]] = false;
    }
    for (auto& s : steps) {
        if (changed[s.diag]) {
            emit(s.diag, 0, 0, 1);
            for (auto edge : s.lower)
                emit(edge.slot, s.diag, 0, 2);
        }
        for (auto u : s.updates) {
            emit(u.slot, u.lower, u.upper, 0);
            changed[u.slot] = true;
        }
    }
    flush();
    shape.n = a.n;
    shape.slots = a.slots;
    // Forward and reverse calls share each initial plan. Use the union of
    // possible sources, including both M and M^H for the noise derivative.
    std::vector<bool> direct(a.n), transposed(a.n);
    for (size_t i = 1; i < m.signal_rhs.size(); i += 2)
        direct[m.signal_rhs[i]] = true;
    for (int port : ports)
        transposed[port] = true;
    if (detectors) {
        for (auto [r, c] : m.m.entries)
            direct[r] = direct[c] = true;
        for (int i = 0; i < detectors * a.n; ++i)
            if (m.selectors[i] != Cx{}) transposed[i % a.n] = true;
    }
    for (int k = 0; k < a.n; ++k) {
        if (direct[a.order[k]]) rhs_indices[0].push_back(k);
        if (transposed[a.order[k]]) rhs_indices[1].push_back(k);
    }

    auto triangular = [&](bool tr, bool first) {
        // A correction can have a dense residual. Only the initial solve can
        // discard updates from unreachable rows, in both substitution passes.
        std::vector<bool> live(a.n, !first);
        if (first)
            for (int k : rhs_indices[tr]) live[k] = true;
        for (int k = 0; k < a.n; ++k) {
            if (!live[k]) continue;
            const auto& s = steps[k];
            if (tr && changed[s.diag]) emit(k, s.diag, k, 4);
            for (auto e : tr ? s.upper : s.lower) {
                live[e.index] = true;
                emit(e.index, e.slot, k, 3);
            }
        }
        flush();
        for (int k = a.n; k-- > 0;) {
            const auto& s = steps[k];
            for (auto e : tr ? s.lower : s.upper) {
                if (!live[e.index]) continue;
                live[k] = true;
                emit(k, e.slot, e.index, 3);
            }
            if (!tr && live[k] && changed[s.diag]) emit(k, s.diag, k, 4);
        }
        flush();
    };
    for (bool first : {false, true}) {
        auto& range = first ? initial : shape.range;
        range.direct = ops.size(); // The full plan starts immediately after factorization.
        triangular(false, first);
        range.transposed = ops.size();
        triangular(true, first);
        range.end = ops.size();
    }
    plan = [device newBufferWithBytes:ops.data()
                               length:ops.size() * sizeof(Op)
                              options:MTLResourceStorageModeShared];
    if (!plan) throw std::runtime_error("Metal LU plan allocation failed");
}

// Replicas share immutable analysis and kernels. Each creates its own queue,
// mutable state and buffers, including when the source has already run.
MetalSweep::MetalSweep(const MetalSweep& src)
    : initial(src.initial), shape(src.shape), m(src.m), detectors(src.detectors), swept_noise(src.swept_noise), ports(src.ports),
      rhs_indices{src.rhs_indices[0], src.rhs_indices[1]}, spans(src.spans), saved(src.saved),
      device(src.device), factor_pipeline(src.factor_pipeline), solve_pipeline(src.solve_pipeline),
      plan(src.plan) {
    if (!queue) throw std::runtime_error("Metal queue unavailable");
    shape.count = 0;
}

id<MTLCommandBuffer> MetalSweep::submit(int mode, bool first) {
    auto config = shape;
    // Forward has one direct RHS followed by detector adjoints.
    // Reverse has one direct RHS per detector, then the signal adjoint.
    config.direct_count = mode == 2 ? shape.count * detectors : shape.count;
    if (first) config.range = initial;
    auto cmd = [queue commandBuffer];
    auto encoder = [cmd computeCommandEncoder];
    if (!encoder) throw std::runtime_error("Metal encoder unavailable");
    auto pipeline = mode ? solve_pipeline : factor_pipeline;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:lu offset:0 atIndex:0];
    if (mode) [encoder setBuffer:vectors offset:0 atIndex:1];
    [encoder setBuffer:plan offset:0 atIndex:2];
    if (mode) [encoder setBuffer:converged offset:0 atIndex:4];
    [encoder setBytes:&config length:sizeof(config) atIndex:3];
    unsigned count = shape.count * (mode ? 1 + detectors : 1);

    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
    [cmd commit];
    return cmd;
}

void MetalSweep::finish(id<MTLCommandBuffer> cmd) {
    [cmd waitUntilCompleted];
    if (cmd.error) throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    gpu_seconds += cmd.GPUEndTime - cmd.GPUStartTime;
    ++dispatches;
}
} // namespace difo

#import <QuartzCore/QuartzCore.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "model.h"
#include "workers.h"
#include <stdexcept>

namespace difo {
using Pair = std::complex<float>;

struct MetalScreen {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> pipeline, assembly;
    id<MTLBuffer> inputs, results, matrix;
    int capacity = 0;
    Model& m;
    bool noise;

    MetalScreen(Model& model, const char* source, bool quantum) : m(model), noise(quantum) {
        if (!queue) throw std::runtime_error("Metal device or queue unavailable");
        if (!m.share_entries || m.nd != 1)
            throw std::invalid_argument("Expected one detector frequency sweep");
        NSError* error = nil;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else throw std::runtime_error("Metal requires macOS 15 or newer");
        auto lib = [device newLibraryWithSource:@(source) options:options error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto assemble = [lib newFunctionWithName:@"assemble"];
        if (!assemble) throw std::runtime_error("Missing Metal assembly function");
        assembly = [device newComputePipelineStateWithFunction:assemble error:&error];
        if (!assembly) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto fn = [lib newFunctionWithName:@"screen"];
        if (!fn) throw std::runtime_error("Missing Metal screen function");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
    }

    size_t rows() const { return m.ns_rows; }

    id<MTLCommandBuffer> submit(int batch, const Cx* p, Cx* carrier, double* times) {
        auto start = CACurrentMediaTime();
        const int rows = m.ns_rows;
        const size_t stride = m.signal_base.size() + m.signal_entries.tape_size + m.nc +
                              (noise ? m.ns + m.noise_base.size() : 0);
        if (batch <= 0 || size_t(batch) * rows > INT_MAX / m.signal_base.size() ||
            size_t(batch) > INT_MAX / stride)
            throw std::invalid_argument("Metal screen exceeds index range");
        if (batch > capacity) {
            capacity = 0;
            inputs = [device newBufferWithLength:batch * stride * sizeof(Pair) options:MTLResourceStorageModeShared];
            results = [device newBufferWithLength:batch * rows * sizeof(Pair) options:MTLResourceStorageModeShared];
            matrix = [device newBufferWithLength:batch * m.signal_base.size() * rows * sizeof(Pair)
                                        options:MTLResourceStorageModePrivate];
            if (!inputs || !results || !matrix) throw std::runtime_error("Metal buffer allocation failed");
            capacity = batch;
        }
        auto data = static_cast<Pair*>(inputs.contents);
        BatchRows jobs;
        run_workers(batch_workers(batch), [&](int) {
            Model::Lane lane;
            auto& w = lane.scratch;
            auto& c = w.streamed_carrier;
            for (size_t i = jobs.claim(); i < size_t(batch); i = jobs.claim()) {
                auto src = p + i * m.np;
                m.prepare(lane.state, src);
                m.run_carrier(lane.state, w, c, src, 0, true);
                m.prepare_entries(lane.state, w, c, true);
                if (carrier) m.copy_carrier(c, 0, carrier + i * m.nc);
                auto dst = data + stride * i;
                for (auto v : c.solution) *dst++ = Pair(v);
                if (noise) {
                    for (auto v : c.selectors) *dst++ = Pair(v);
                    for (auto v : lane.state.noise_const) *dst++ = Pair(v);
                }
                for (auto v : lane.state.signal_const) *dst++ = Pair(v);
                for (auto v : w.signal_parts.values) *dst++ = Pair(v);
            }
        });
        times[0] = CACurrentMediaTime() - start;
        auto cmd = [queue commandBuffer];
        auto encoder = [cmd computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Metal encoder unavailable");

        [encoder setBuffer:inputs offset:0 atIndex:0];
        [encoder setBuffer:results offset:0 atIndex:1];
        [encoder setBuffer:matrix offset:0 atIndex:2];
        [encoder setComputePipelineState:assembly];
        [encoder dispatchThreads:MTLSizeMake(batch * rows,1,1)
           threadsPerThreadgroup:MTLSizeMake(assembly.threadExecutionWidth,1,1)];
        [encoder setComputePipelineState:pipeline];
        [encoder dispatchThreads:MTLSizeMake(batch * rows,1,1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [cmd commit];
        return cmd;
    }
};
}
using namespace difo;
static thread_local std::string message;
extern "C" const char* screen_create(Model* m, const char* source, bool noise, MetalScreen** result) {
    @autoreleasepool {
        try { *result = new MetalScreen(*m, source, noise); return nullptr; }
        catch (const std::exception& e) { message = e.what(); return message.c_str(); }
    }
}
extern "C" void screen_destroy(MetalScreen* s) { delete s; }
// Keep the GPU busy while the CPU prepares the next modulation.
extern "C" const char* screen_run_three(MetalScreen** sweeps, int batch, const Cx** inputs,
                                  Cx* carrier, Pair* out, double* times) {
    @autoreleasepool {
        id<MTLCommandBuffer> commands[3] = {};
        try {
            for (int i = 0; i < 3; ++i)
                commands[i] = sweeps[i]->submit(batch, inputs[i], i ? nullptr : carrier, times + 2*i);
        } catch (const std::exception& e) {
            for (auto cmd : commands) [cmd waitUntilCompleted];
            message = e.what();
            return message.c_str();
        }
        for (auto cmd : commands) [cmd waitUntilCompleted];
        for (int i = 0; i < 3; ++i) {
            auto cmd = commands[i];
            if (cmd.error) {
                message = cmd.error.localizedDescription.UTF8String;
                return message.c_str();
            }
            times[2*i+1] = cmd.GPUEndTime - cmd.GPUStartTime;
            const size_t count = size_t(batch) * sweeps[i]->rows();
            memcpy(out + i * count, sweeps[i]->results.contents, count * sizeof(Pair));
        }
        return nullptr;
    }
}

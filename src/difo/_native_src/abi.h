// The ctypes ABI also uses NumPy's native int32, float64 and complex128 layouts.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#if defined(_WIN32) || defined(__CYGWIN__)
#define DIFO_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define DIFO_EXPORT __attribute__((visibility("default")))
#else
#define DIFO_EXPORT
#endif

namespace difo {
using Cx = std::complex<double>;
using Vec = std::vector<Cx>;
using Int = std::int32_t;
static_assert(sizeof(Cx) == 2 * sizeof(double));

constexpr std::uint32_t DIFO_ABI_MAJOR = 2;

struct DifoStats {
    std::uint64_t forward_calls;
    std::uint64_t backward_calls;
    std::uint64_t sensitivity_calls;
    std::uint64_t carrier_refinements;
    std::uint64_t signal_refinements;
    std::uint64_t dense_fallbacks;
    std::uint64_t phase_entries_ns;
    std::uint64_t phase_factor_ns;
    std::uint64_t phase_solve_ns;
    std::uint64_t phase_noise_ns;
    std::uint64_t phase_adjoint_ns;
    std::int32_t last_workers;
    std::int32_t reserved;
};

template<class T>
struct Buffer {
    const T* data;
    std::size_t size;
    std::vector<T> copy() const { return size ? std::vector<T>(data, data + size) : std::vector<T>{}; }
};

// Keep the layouts in sync with _native.py and the opcodes with _native_programs.py.
enum Op : Int {
    input, literal, add, sub, mul, div, neg, square, cosine, sine, exp,
    sqrt, conjugate, projection, cosh, sinh
};
struct Instruction {
    Int op, left, right, is_complex;
    Cx value;
};
struct ProgramSpec {
    Buffer<Instruction> code;
    Int outputs[4];
};

struct EntrySpec {
    // One row per evaluation: (program, first binding, binding count, sweep dependent).
    Buffer<Int> evaluations;
    Buffer<Int> inputs;  // fixed-width row of parameter indices for each evaluation
    Buffer<Int> bindings;  // (slot of the entry, index of the program output)
    Int width;
};

struct ModelSpec {
    Int parameters, carrier_size, signal_size, detector_count;
    Int carrier_rows, signal_rows;
    double noise_scale;
    Buffer<ProgramSpec> programs;
    EntrySpec carrier_entries, signal_entries, noise_entries;
    Buffer<Int> carrier_changing, signal_changing;
    Buffer<Cx> carrier_values, signal_values;
    Buffer<Int> carrier_positions, signal_positions, noise_positions;
    Buffer<Cx> carrier_base, signal_base, noise_base, selectors;
    Buffer<Int> placements;  // (signal slot, carrier unknown)
    Buffer<Int> phases;  // (selector slot, parameter index)
};
}

extern "C" {
DIFO_EXPORT std::uint64_t difo_abi_version();
DIFO_EXPORT void* difo_create(const difo::ModelSpec* spec);
DIFO_EXPORT void difo_destroy(void* context);
DIFO_EXPORT const char* difo_error();
DIFO_EXPORT void difo_set_worker_limit(int count);
DIFO_EXPORT int difo_last_stats(void* context, difo::DifoStats* out);
DIFO_EXPORT int difo_run_forward(void* context, int batch, bool complex_params, const difo::Cx* p,
                difo::Cx* carrier, difo::Cx* signal, double* noise, bool retain, bool bounded);
DIFO_EXPORT int difo_run_backward(void* context, int batch, bool complex_params, const difo::Cx* p,
                 const difo::Cx* carrier, const difo::Cx* signal, const double* noise,
                 difo::Cx* gradient, bool bounded);
DIFO_EXPORT int difo_sensitivity(void* context, int batch, bool complex_params, const difo::Cx* p,
                     difo::Int first, difo::Int second, difo::Int detector,
                     double* values, difo::Cx* gradients);
}

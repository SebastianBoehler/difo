// The ctypes ABI also uses NumPy's native int32, float64 and complex128 layouts.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace difo {
using Cx = std::complex<double>;
using Vec = std::vector<Cx>;
using Int = std::int32_t;
static_assert(sizeof(Cx) == 2 * sizeof(double));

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
void* difo_create(const difo::ModelSpec* spec);
void difo_destroy(void* context);
const char* difo_error();
int difo_run_forward(void* context, int batch, bool complex_params, const difo::Cx* p,
                difo::Cx* carrier, difo::Cx* signal, double* noise, bool retain, bool bounded);
int difo_run_backward(void* context, int batch, bool complex_params, const difo::Cx* p,
                 const difo::Cx* carrier, const difo::Cx* signal, const double* noise,
                 difo::Cx* gradient, bool bounded);
int difo_sensitivity(void* context, int batch, bool complex_params, const difo::Cx* p,
                     difo::Int first, difo::Int second, difo::Int detector,
                     double* values, difo::Cx* gradients);
}

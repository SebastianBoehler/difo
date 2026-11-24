#include "model.h"

#include <exception>
#include <string>

namespace {
thread_local std::string error;
template<typename T, typename F>
T checked(T failure, F fn) noexcept {
    try {
        return fn();
    } catch (const std::exception& exc) {
        error = exc.what();
    } catch (...) {
        error = "Unknown native kernel error";
    }
    return failure;
}
}

using difo::Cx;
using difo::Model;
using difo::ModelSpec;

extern "C" void* difo_create(const ModelSpec* spec) {
    return checked<void*>(nullptr, [&] { return new Model(*spec); });
}

extern "C" void difo_destroy(void* context) {
    delete static_cast<Model*>(context);
}

extern "C" const char* difo_error() { return error.c_str(); }

extern "C" int difo_run_forward(void* context, int batch, bool cx, const Cx* p,
                           Cx* carrier, Cx* signal, double* noise, bool retain, bool bounded) {
    return checked(1, [&] {
        static_cast<Model*>(context)->forward(batch, cx, p, carrier, signal, noise, retain, bounded);
        return 0;
    });
}

extern "C" int difo_run_backward(void* context, int batch, bool cx, const Cx* p,
                            const Cx* carrier, const Cx* signal, const double* noise, Cx* gradient,
                            bool bounded) {
    return checked(1, [&] {
        static_cast<Model*>(context)->backward(batch, cx, p, carrier, signal, noise, gradient, bounded);
        return 0;
    });
}

extern "C" int difo_sensitivity(void* context, int batch, bool cx, const Cx* p,
                                 difo::Int first, difo::Int second, difo::Int detector,
                                 double* values, Cx* gradients) {
    return checked(1, [&] {
        static_cast<Model*>(context)->sensitivity(batch, cx, p, first, second, detector, values, gradients);
        return 0;
    });
}

#pragma once
#include "arithmetic.h"
#include "entries.h"

#include <cmath>

namespace difo {
namespace {
#if defined(__GNUC__) || defined(__clang__)
#define DIFO_INLINE inline __attribute__((always_inline))
#else
#define DIFO_INLINE inline
#endif

// Dispatch frequent opcodes once per group so the inner loops specialize.
template<class Apply>
DIFO_INLINE void dispatch(Int op, Apply apply) {
    switch (op) {
    case mul: apply(mul); break;
    case div: apply(div); break;
    case exp: apply(exp); break;
    case add: apply(add); break;
    case input: apply(input); break;
    default: apply(op);
    }
}

template<class Values>
DIFO_INLINE void step(const Instruction& ins, std::size_t i, const Int* inputs, const Cx* p,
                     const std::vector<unsigned char>& types, Values v) {
    const Int op = ins.op, l = ins.left, r = ins.right;
    if (op == input) {
        v[i] = p[inputs[l]];
        return;
    }
    if (op == literal) {
        v[i] = ins.value;
        return;
    }
    const Cx x = v[l], y = r < 0 ? Cx{} : v[r];
    const double a = x.real(), b = y.real();
    const bool c = types[i];
    switch (op) {
    case add: v[i] = c ? x + y : Cx(a + b); break;
    case sub: v[i] = c ? x - y : Cx(a - b); break;
    case mul: v[i] = c ? x * y : Cx(a * b); break;
    case div: v[i] = c ? (types[r] ? x / y : x / b) : Cx(a / b); break;
    case neg: v[i] = c ? -x : Cx(-a); break;
    case square: v[i] = c ? x * x : Cx(a * a); break;
    case cosine: v[i] = c ? std::cos(x) : Cx(std::cos(a)); break;
    case sine: v[i] = c ? std::sin(x) : Cx(std::sin(a)); break;
    case exp:
        if (!c) v[i] = std::exp(a);
        else if (a == 0 && std::isfinite(x.imag())) v[i] = std::polar(1.0, x.imag());
        else v[i] = std::exp(x);
        break;
    case sqrt: v[i] = c ? std::sqrt(x) : Cx(std::sqrt(a)); break;
    case conjugate: v[i] = c ? std::conj(x) : x; break;
    case cosh: v[i] = c ? std::cosh(x) : Cx(std::cosh(a)); break;
    case sinh: v[i] = c ? std::sinh(x) : Cx(std::sinh(a)); break;
    case projection:
        v[i] = c ? std::sqrt((1.0 - x) * (1.0 + x)) : Cx(std::sqrt((1 - a) * (1 + a)));
        if (c && a > 1 && x.imag() == 0) v[i] = Cx(v[i].real(), -std::abs(v[i].imag()));
        break;
    }
}

// The reverse of step for instruction i with cotangent `seed`; accumulate(index, value) receives
// the cotangents of its operands.
template<class Values, class Accumulate>
DIFO_INLINE void pull(Int op, const std::vector<Instruction>& code, std::size_t i, Cx seed, const Int* inputs,
                     Cx* p_bar, bool cx, const std::vector<unsigned char>& types, Values v,
                     Accumulate&& accumulate) {
    const Int l = code[i].left, r = code[i].right;
    if (op == input) {
        p_bar[inputs[l]] += cx ? seed : Cx(seed.real());
        return;
    }
    if (op == literal) return;
    const Cx x = v[l], y = r < 0 ? Cx{} : v[r];
    const double a = x.real();
    const bool c = types[i];
    switch (op) {
    case add: accumulate(l, seed); accumulate(r, seed); break;
    case sub: accumulate(l, seed); accumulate(r, -seed); break;
    case mul: accumulate(l, seed * y); accumulate(r, seed * x); break;
    case div:
        accumulate(l, types[r] ? seed / y : seed / y.real());
        if (code[r].op != literal) accumulate(r, -seed * (v[i] / y));
        break;
    case neg: accumulate(l, -seed); break;
    case square: accumulate(l, seed * (2.0 * x)); break;
    case cosine: accumulate(l, -seed * (c ? std::sin(x) : Cx(std::sin(a)))); break;
    case sine: accumulate(l, seed * (c ? std::cos(x) : Cx(std::cos(a)))); break;
    case exp: accumulate(l, seed * v[i]); break;
    case sqrt: accumulate(l, seed * (c ? 0.5 / v[i] : Cx(0.5 / v[i].real()))); break;
    case conjugate: accumulate(l, c ? std::conj(seed) : seed); break;
    case cosh: accumulate(l, seed * (c ? std::sinh(x) : Cx(std::sinh(a)))); break;
    case sinh: accumulate(l, seed * (c ? std::cosh(x) : Cx(std::cosh(a)))); break;
    case projection:
        accumulate(l, c ? (-x * seed) / std::sqrt(1.0 - x * x)
                        : (-a * seed) / std::sqrt(1.0 - a * a));
        break;
    }
}
#undef DIFO_INLINE
}

template<class T> struct TapeRow {
    T* data;
    Int stride;
    T& operator[](std::size_t i) const { return data[i * stride]; }
};

// Contiguous columns let the compiler vectorize the most common derivatives.
// Read the seed before either update, even if the two operands alias.
inline bool pull_products(const Instruction& ins, Int i, const Variant& part, Int n, Cx* held, const Cx* v) {
    const auto* seed = held + i * n;
    if (ins.op == mul && part.differentiable[ins.left] && part.differentiable[ins.right]) {
        for (Int j = 0; j < n; ++j) {
            held[ins.left * n + j] += product(seed[j], v[ins.right * n + j]);
            held[ins.right * n + j] += product(seed[j], v[ins.left * n + j]);
        }
        return true;
    }
    if (ins.op != exp && ins.op != mul) return false;
    const bool left = ins.op == exp || part.differentiable[ins.left];
    auto* out = held + (left ? ins.left : ins.right) * n;
    const auto* factor = v + (ins.op == exp ? i : left ? ins.right : ins.left) * n;
    for (Int j = 0; j < n; ++j) out[j] += product(seed[j], factor[j]);
    return true;
}
}

#include "linalg.h"

#include <cfloat>
#include <cmath>
#include <numeric>

namespace difo {
namespace {
// Use hardware FMA where available. Baseline x86-64 can instead accumulate
// in its wider floating-point format without calling a software FMA.
#if defined(__x86_64__) && !defined(__FMA__) && LDBL_MANT_DIG > DBL_MANT_DIG
struct Residual {
    long double real, imag;

    explicit Residual(Cx rhs) : real(rhs.real()), imag(rhs.imag()) {}

    void subtract(Cx a, Cx x) {
        real -= static_cast<long double>(a.real()) * x.real() - static_cast<long double>(a.imag()) * x.imag();
        imag -= static_cast<long double>(a.real()) * x.imag() + static_cast<long double>(a.imag()) * x.real();
    }

    Cx value() const { return {static_cast<double>(real), static_cast<double>(imag)}; }
};
#else
struct Residual {
    Cx hi, lo;

    explicit Residual(Cx rhs) : hi(rhs), lo{} {}

    void add_scaled(Cx x, double a) {
        const Cx product = a * x;
        const Cx sum = hi + product;
        const Cx right = sum - hi;
        // TwoSum recovers rounding in the sum. FMA recovers rounding in
        // each product, including when the final residual nearly cancels.
        const Cx remainder(std::fma(a, x.real(), -product.real()),
                           std::fma(a, x.imag(), -product.imag()));
        lo += ((hi - (sum - right)) + (product - right)) + remainder;
        hi = sum;
    }

    void subtract(Cx a, Cx x) {
        add_scaled(x, -a.real());
        add_scaled(Cx(x.imag(), -x.real()), a.imag());
    }

    Cx value() const { return hi + lo; }
};
#endif

template<bool conjugate, typename Terms>
void residual_rows(const std::vector<Int>& offsets, const Terms& terms, const Vec& values,
                   const Cx* x, const Cx* rhs, Cx* result) {
    for (std::size_t row = 0; row + 1 < offsets.size(); ++row) {
        Residual sum(rhs[row]);
        for (Int i = offsets[row]; i < offsets[row + 1]; ++i) {
            const auto [slot, column] = terms[i];
            const Cx value = values[slot];
            sum.subtract(conjugate ? std::conj(value) : value, x[column]);
        }
        result[row] = sum.value();
    }
}
}

Pattern::Rows::Rows(Int size, const std::vector<Position>& entries, bool transposed)
    : offsets(std::size_t(size) + 1), terms(entries.size()) {
    for (auto [r, c] : entries) ++offsets[(transposed ? c : r) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto [r, c] = entries[i];
        terms[next[transposed ? c : r]++] = {static_cast<Int>(i), transposed ? r : c};
    }
}

void Pattern::residual(const Vec& values, const Cx* x, const Cx* rhs, Cx* result, Trans trans) const {
    const auto& plan = trans == normal ? rows : columns;
    if (trans == hermitian)
        residual_rows<true>(plan.offsets, plan.terms, values, x, rhs, result);
    else
        residual_rows<false>(plan.offsets, plan.terms, values, x, rhs, result);
}
}

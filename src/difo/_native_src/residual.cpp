#include "linalg.h"
#include "arithmetic.h"

#include <cmath>
#include <numeric>

namespace difo {
namespace {
// b - A x in double-double (Ogita, Rump and Oishi's Dot2): every product's rounding error
// is recovered exactly, every sum's by TwoSum, and the errors are added in double.
struct Residual {
    Cx hi, lo;

    explicit Residual(Cx rhs) : hi(rhs), lo{} {}

    void add(Cx product, Cx remainder) {
        const Cx sum = hi + product;
        const Cx right = sum - hi;
        lo += ((hi - (sum - right)) + (product - right)) + remainder;
        hi = sum;
    }

    void add_scaled(Cx x, double a) {
        const Cx p = a * x;
        add(p, {product_error(a, x.real(), p.real()), product_error(a, x.imag(), p.imag())});
    }

    void subtract(Cx a, Cx x) {
        if (a == Cx(1)) {
            add(-x, {});
            return;
        }
        add_scaled(x, -a.real());
        add_scaled(Cx(x.imag(), -x.real()), a.imag());
    }

    // the low part of a solution carried as hi + lo: its products are far below the
    // rounding of the sum, so plain arithmetic suffices
    void subtract_low(Cx a, Cx x) { lo -= product(a, x); }

    Cx value() const { return hi + lo; }
};

template<bool conjugate, bool low, typename Terms>
void residual_rows(const std::vector<Int>& offsets, const Terms& terms, const Vec& values,
                   const Cx* x, const Cx* x_low, const Cx* rhs, Cx* result) {
    for (std::size_t row = 0; row + 1 < offsets.size(); ++row) {
        Residual sum(rhs[row]);
        for (Int i = offsets[row]; i < offsets[row + 1]; ++i) {
            const auto [slot, column] = terms[i];
            const Cx value = conjugate ? std::conj(values[slot]) : values[slot];
            sum.subtract(value, x[column]);
            if constexpr (low) sum.subtract_low(value, x_low[column]);
        }
        result[row] = sum.value();
    }
}

template<bool conjugate, typename Terms>
void residual_rows(const std::vector<Int>& offsets, const Terms& terms, const Vec& values,
                   const Cx* x, const Cx* x_low, const Cx* rhs, Cx* result) {
    if (x_low)
        residual_rows<conjugate, true>(offsets, terms, values, x, x_low, rhs, result);
    else
        residual_rows<conjugate, false>(offsets, terms, values, x, x_low, rhs, result);
}
}

Cx compensated_determinant(Cx a, Cx b, Cx c, Cx d) {
    Residual det(Cx{});
    det.subtract(-a, d);
    det.subtract(b, c);
    return det.value();
}

double Pattern::quadratic(const Vec& values, const Cx* x) const {
    // Fuse the compensated Mx and real(x^H Mx), in the original row order.
    DdReal acc;
    for (Int i = 0; i < size; ++i) {
        if (rows.offsets[i] == rows.offsets[i + 1]) continue;
        Residual sum(Cx{});
        for (Int j = rows.offsets[i]; j < rows.offsets[i + 1]; ++j) {
            const auto [slot, column] = rows.terms[j];
            sum.subtract(values[slot], x[column]);
        }
        const Cx negative = sum.value();
        acc.add_prod(x[i].real(), negative.real());
        acc.add_prod(x[i].imag(), negative.imag());
    }
    return -acc.value();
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

void Pattern::residual(const Vec& values, const Cx* x, const Cx* x_low, const Cx* rhs, Cx* result,
                       Trans trans) const {
    const auto& plan = trans == normal ? rows : columns;
    if (trans == hermitian)
        residual_rows<true>(plan.offsets, plan.terms, values, x, x_low, rhs, result);
    else
        residual_rows<false>(plan.offsets, plan.terms, values, x, x_low, rhs, result);
}
}

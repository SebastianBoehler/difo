#include "linalg.h"
#include "arithmetic.h"

#include <cmath>
#include <numeric>

namespace difo {
namespace {
// The rounding error of a * b, exactly: one FMA where the target has it, Dekker's
// splitting otherwise (baseline x86-64; a library fma would be a slow software routine).
// Both need IEEE double arithmetic without contraction (the build uses -ffp-contract=off).
inline double product_error(double a, double b, double p) {
#if (defined(__FMA__) || defined(__aarch64__) || defined(__ARM_FEATURE_FMA)) && !defined(DIFO_NO_FMA)
    return std::fma(a, b, -p);
#else
    constexpr double split = 134217729.0;  // 2^27 + 1
    const double ca = split * a, cb = split * b;
    const double ah = ca - (ca - a), al = a - ah;
    const double bh = cb - (cb - b), bl = b - bh;
    return al * bl - (((p - ah * bh) - al * bh) - ah * bl);
#endif
}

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

double real_dot(const Cx* a, const Cx* b, Int n) {
    // sum Re(conj(a) b) in double-double (Dot2), rounded once
    double sum = 0, low = 0;
    auto add = [&](double x, double y) {
        const double p = x * y, e = product_error(x, y, p);
        const double s = sum + p, right = s - sum;
        low += ((sum - (s - right)) + (p - right)) + e;
        sum = s;
    };
    for (Int i = 0; i < n; ++i) {
        add(a[i].real(), b[i].real());
        add(a[i].imag(), b[i].imag());
    }
    return sum + low;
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

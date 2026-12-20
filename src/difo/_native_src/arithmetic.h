#pragma once
#include "abi.h"

#include <cmath>

namespace difo {
// The optical arrays use NumPy's component-wise complex arithmetic.
inline Cx product(Cx a, Cx b) {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}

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

Cx compensated_determinant(Cx a, Cx b, Cx c, Cx d);

struct DdReal {
    double sum = 0.0;
    double low = 0.0;

    void add_prod(double x, double y) {
        const double p = x * y, e = product_error(x, y, p);
        const double s = sum + p, right = s - sum;
        low += ((sum - (s - right)) + (p - right)) + e;
        sum = s;
    }

    double value() const { return sum + low; }
};
}

#pragma once
#include "abi.h"

namespace difo {
// The optical arrays use NumPy's component-wise complex arithmetic.
inline Cx product(Cx a, Cx b) {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}
}

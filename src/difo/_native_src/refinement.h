#pragma once
#include "abi.h"
#include <cmath>
#include <stdexcept>

namespace difo {
constexpr int correction_limit = 63;

// If one slow mode dominates, d_next is approximately lambda * d_prev.
// Project d_prev onto (d_prev - d_next) to estimate 1/(1-lambda). This
// also works for an oscillating or growing mode. Never test convergence
// on a weighted step. A fresh solve must verify the updated residual.
template <class Read>
Cx correction_weight(const Cx* previous, int n, Read next) {
    double norm = 0, prior = 0;
    Cx inner{};
    for (int k = 0; k < n; ++k) {
        const auto diff = previous[k] - next(k);
        norm += std::norm(diff);
        prior += std::norm(previous[k]);
        inner += std::conj(diff) * previous[k];
    }
    if (!std::isfinite(norm) || !std::isfinite(prior))
        throw std::runtime_error("Nonfinite correction norm");
    if (norm == 0 || prior == 0) return 1;
    const auto weight = inner / norm;
    const double magnitude = std::abs(weight);
    if (!std::isfinite(magnitude)) throw std::runtime_error("Nonfinite refinement weight");
    // Discard implausible scales and poorly aligned extrapolations.
    if (magnitude < 0x1p-10 || magnitude > 0x1p10 || magnitude * magnitude * norm < 0.9 * prior) return 1;
    return weight;
}
} // namespace difo

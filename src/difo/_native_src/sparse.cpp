#include "linalg.h"
#include "arithmetic.h"
#include "refinement.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace difo {
namespace {
using Graph = std::vector<std::set<Int>>;

std::vector<Int> minimum_degree(const Pattern& pattern) {
    const Int n = pattern.size;
    Graph neighbors(n);
    for (auto [r, c] : pattern.entries) {
        if (r != c) {
            neighbors[r].insert(c);
            neighbors[c].insert(r);
        }
    }
    std::set<std::pair<Int, Int>> queue;
    for (Int i = 0; i < n; ++i) queue.emplace(neighbors[i].size(), i);
    std::vector<Int> order;
    order.reserve(n);
    while (!queue.empty()) {
        const Int v = queue.begin()->second;
        queue.erase(queue.begin());
        order.push_back(v);
        const auto& clique = neighbors[v];
        for (Int u : clique) {
            auto& row = neighbors[u];
            queue.erase({static_cast<Int>(row.size()), u});
            row.insert(clique.begin(), clique.end());
            row.erase(v);
            row.erase(u);
            queue.emplace(row.size(), u);
        }
    }
    return order;
}

void require_factor(DenseLU& dense, Int n, Vec& matrix) {
    if (!dense.factor(n, matrix)) throw std::runtime_error("Singular optical system");
}
}

SparseLU::SparseLU(const Pattern& p) : n(p.size), root(n), order(minimum_degree(p)) {
    std::vector<Int> inverse(n);
    for (Int i = 0; i < n; ++i) inverse[order[i]] = i;
    Graph rows(n), cols(n);
    for (auto [r, c] : p.entries) {
        rows[inverse[r]].insert(inverse[c]);
        cols[inverse[c]].insert(inverse[r]);
    }
    for (Int k = 0; k < n; ++k) {
        rows[k].insert(k);
        cols[k].insert(k);
        auto below = cols[k].upper_bound(k);
        auto right = rows[k].upper_bound(k);
        for (auto i = below; i != cols[k].end(); ++i) rows[*i].insert(right, rows[k].end());
        for (auto j = right; j != rows[k].end(); ++j) cols[*j].insert(below, cols[k].end());
    }
    // Like the JAX solver, the dense trailing Schur complement uses partial pivoting.
    while (root > 0) {
        const Int k = root - 1;
        if (std::distance(rows[k].lower_bound(k), rows[k].end()) != n - k ||
            std::distance(cols[k].lower_bound(k), cols[k].end()) != n - k) break;
        --root;
    }
    if (n - root == 1) root = n;

    std::vector<Int> offsets(n + 1, 0), indices;
    for (Int i = 0; i < n; ++i) {
        indices.insert(indices.end(), rows[i].begin(), rows[i].end());
        offsets[i + 1] = static_cast<Int>(indices.size());
    }
    auto slot = [&](Int i, Int j) {
        return static_cast<Int>(std::lower_bound(indices.begin() + offsets[i],
                                                  indices.begin() + offsets[i + 1], j) - indices.begin());
    };
    slots = offsets.back();
    source_slots.reserve(p.entries.size());
    for (auto [r, c] : p.entries) source_slots.push_back(slot(inverse[r], inverse[c]));
    for (Int i = root; i < n; ++i) {
        for (Int j = root; j < n; ++j) root_slots.push_back(slot(i, j));
    }
    steps.reserve(root);
    for (Int k = 0; k < root; ++k) {
        Step step{slot(k, k), {}, {}, {}};
        for (auto i = cols[k].upper_bound(k); i != cols[k].end(); ++i)
            step.lower.push_back({*i, slot(*i, k)});
        for (auto j = rows[k].upper_bound(k); j != rows[k].end(); ++j)
            step.upper.push_back({*j, slot(k, *j)});
        for (const auto& lo : step.lower) {
            for (const auto& up : step.upper)
                step.updates.push_back({slot(lo.index, up.index), lo.slot, up.slot});
        }
        steps.push_back(std::move(step));
    }
}

std::size_t SparseLU::factor_bytes() const {
    return (source_slots.size() + slots + n) * sizeof(Cx)
           + root_slots.size() * sizeof(DenseLU::Entry) + 2 * (n - root) * sizeof(Int);
}

void SparseLU::factor(const Pattern& p, Factor& f, Vec& matrix) const {
    f.full_dense = false;
    f.values.assign(slots, {});
    f.inverse_diagonal.resize(root);
    for (std::size_t i = 0; i < source_slots.size(); ++i) f.values[source_slots[i]] = f.original[i];
    for (Int k = 0; k < root; ++k) {
        const auto& step = steps[k];
        const Cx pivot = f.values[step.diag];
        // Optical and mechanical equations have different units. Small relative
        // column pivots alone do not justify switching to a dense factorization.
        if (pivot == Cx{} || !std::isfinite(pivot.real()) || !std::isfinite(pivot.imag())) {
            f.full_dense = true;
            matrix.assign(std::size_t(n) * n, {});
            for (std::size_t i = 0; i < p.entries.size(); ++i) {
                auto [r, c] = p.entries[i];
                matrix[r * n + c] = f.original[i];
            }
            require_factor(f.dense, n, matrix);
            return;
        }
        // Most optical equations have an untouched unit diagonal.
        if (pivot == Cx(1)) {
            f.inverse_diagonal[k] = Cx(1);
        } else {
            const Cx inv = f.inverse_diagonal[k] = 1.0 / pivot;
            for (const auto& edge : step.lower) f.values[edge.slot] = product(f.values[edge.slot], inv);
        }
        for (const auto& update : step.updates)
            f.values[update.slot] -= product(f.values[update.lower], f.values[update.upper]);
    }
    if (root < n) {
        matrix.resize(root_slots.size());
        for (std::size_t i = 0; i < root_slots.size(); ++i) matrix[i] = f.values[root_slots[i]];
        require_factor(f.dense, n - root, matrix);
    }
}

void SparseLU::triangular(const Factor& f, const Cx* b, Cx* x, Cx* work, Trans trans) const {
    if (f.full_dense) {
        f.dense.solve(b, x, work, trans);
        return;
    }
    const bool tr = trans != normal, conj = trans == hermitian;
    for (Int k = 0; k < n; ++k) work[k] = conj ? std::conj(b[order[k]]) : b[order[k]];
    for (Int k = 0; k < root; ++k) {
        if (tr && f.inverse_diagonal[k] != Cx(1)) work[k] = product(work[k], f.inverse_diagonal[k]);
        const Cx v = work[k];
        for (const auto& edge : tr ? steps[k].upper : steps[k].lower)
            work[edge.index] -= product(f.values[edge.slot], v);
    }
    if (root < n) f.dense.solve(work + root, work + root, work + n, tr ? transpose : normal);
    for (Int k = root; k-- > 0;) {
        Cx v = work[k];
        for (const auto& edge : tr ? steps[k].lower : steps[k].upper)
            v -= product(f.values[edge.slot], work[edge.index]);
        work[k] = tr || f.inverse_diagonal[k] == Cx(1) ? v : product(v, f.inverse_diagonal[k]);
    }
    for (Int k = 0; k < n; ++k) x[order[k]] = conj ? std::conj(work[k]) : work[k];
}

void SparseLU::solve(const Pattern& p, const Factor& f, const Cx* b, Cx* x,
                     Vec& scratch, Trans trans) const {
    // Iterative refinement on a double-double residual, with the solution carried as the
    // unevaluated sum x + low: when cond(A) * eps < 1 it targets componentwise residual
    // accuracy to double precision (within ~1 ULP on final x + low rounding), so a dark
    // port far below the largest component is resolved alongside a bright one. It ends once
    // a correction changes no component by more than a unit roundoff, or once the next one, predicted
    // from the rate of convergence (change^2 / previous change, the first solve counting as
    // a change of one), would not. Slow solves continue in pairs past ten
    // corrections. A stalled correction alone does not certify the solution.
    constexpr int standard_steps = 10;
    constexpr double settled = 0x1p-53, floor = 0x1p-100;
    scratch.resize(std::size_t(5) * n);
    Cx *residual = scratch.data(), *delta = residual + n, *low = delta + n, *work = low + n;
    triangular(f, b, x, work, trans);
    std::fill_n(low, n, Cx{});
    double previous = 1;
    Vec last;
    for (int step = 1; step <= correction_limit; ++step) {
        p.residual(f.original, x, step == 1 ? nullptr : low, b, residual, trans);
        triangular(f, residual, delta, work, trans);
        if (step > standard_steps) {
            if (step % 2) {
                last.assign(delta, delta + n);
            } else {
                const auto weight = correction_weight(last.data(), n, [&](Int k) { return delta[k]; });
                for (Int k = 0; k < n; ++k) delta[k] *= weight;
            }
        }
        double scale = 0;
        for (Int k = 0; k < n; ++k) scale = std::max(scale, std::abs(x[k].real()) + std::abs(x[k].imag()));
        const double smallest = floor * scale;
        double change = 0, largest = 0;
        for (Int k = 0; k < n; ++k) {
            const double size = std::abs(x[k].real()) + std::abs(x[k].imag());
            const double moved = std::abs(delta[k].real()) + std::abs(delta[k].imag());
            if (!std::isfinite(size) || !std::isfinite(moved))
                throw std::runtime_error("Nonfinite sparse correction");
            largest = std::max(largest, moved);
            if (moved > smallest) change = std::max(change, moved / std::max(size, smallest));
            // x + low + delta as a new unevaluated sum (TwoSum per part)
            const Cx sum = x[k] + delta[k], right = sum - x[k];
            const Cx error = (x[k] - (sum - right)) + (delta[k] - right) + low[k];
            x[k] = sum + error;
            low[k] = error - (x[k] - sum);
        }
        const bool done = step > standard_steps
            ? (step % 2 && change <= settled)
            : (change <= settled || change * change <= settled * std::min(previous, 1.0));
        // Dark components can reach the limit of a double-double residual
        // before componentwise convergence. Require the old stall test AND
        // a normwise correction below unit roundoff before stopping there.
        const bool stalled = step > 1 && change <= 0x1p-10 && change > 0.5 * previous &&
                             largest <= settled * scale && (step <= standard_steps || step % 2);
        if (done || stalled) {
            f.last_steps = static_cast<std::uint32_t>(step);
            for (Int k = 0; k < n; ++k) {
                x[k] += low[k];
                if (!std::isfinite(x[k].real()) || !std::isfinite(x[k].imag()))
                    throw std::runtime_error("Nonfinite sparse solution");
            }
            return;
        }
        previous = change;
    }
    throw std::runtime_error("Sparse refinement did not converge");
}
}

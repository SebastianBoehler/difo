#include "linalg.h"
#include "arithmetic.h"

#include <algorithm>
#include <numeric>

namespace difo {
namespace {
std::vector<Position> positions(const std::vector<Int>& flat, Int width) {
    std::vector<Position> entries;
    entries.reserve(flat.size());
    for (Int i : flat) entries.push_back({i / width, i % width});
    return entries;
}
}

Pattern::Pattern(Int n, const std::vector<Int>& flat, Int width)
    : size(n), entries(positions(flat, width)), rows(n, entries, false), columns(n, entries, true) {}

void Pattern::multiply(const Vec& values, const Cx* x, Cx* y, Trans trans) const {
    std::fill_n(y, size, Cx{});
    for (std::size_t i = 0; i < entries.size(); ++i) {
        auto [r, c] = entries[i];
        if (trans == normal) y[r] += product(values[i], x[c]);
        else if (trans == transpose) y[c] += product(values[i], x[r]);
        else y[c] += product(std::conj(values[i]), x[r]);
    }
}

void Pattern::add_outer(Vec& dest, const Cx* x, const Cx* y, double scale, bool conj) const {
    for (std::size_t i = 0; i < entries.size(); ++i) {
        auto [r, c] = entries[i];
        Cx term = product(x[r], y[c]);
        dest[i] += scale * (conj ? std::conj(term) : term);
    }
}

bool DenseLU::factor(Int n, Vec& a) {
    size = n;
    if (n == 2) {
        auto norm = [](Cx x) { return std::abs(x.real()) + std::abs(x.imag()); };
        swapped = norm(a[2]) > norm(a[0]);
        const Int i = swapped ? 2 : 0, j = 2 - i;
        if (!(norm(a[i]) > 0)) return false;
        inv0 = 1.0 / a[i];
        u01 = a[i + 1];
        l10 = a[j] == Cx{} ? Cx{} : a[j] / a[i];
        Cx last = a[j + 1];
        if (l10 != Cx{} && u01 != Cx{}) last -= product(l10, u01);
        // A rounded multiplier can cancel the entire second pivot. Recover
        // ad - bc from the original entries before declaring singularity.
        if (last == Cx{} && a[j] != Cx{} && u01 != Cx{})
            last = compensated_determinant(a[i], u01, a[j], a[j + 1]) / a[i];
        if (!(norm(last) > 0)) return false;
        inv1 = 1.0 / last;
        return true;
    }
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    upper.reserve(n);
    for (Int k = 0; k < n; ++k) {
        Int pivot = k;
        double best = 0;
        for (Int i = k; i < n; ++i) {
            Cx v = a[i * n + k];
            double norm = std::abs(v.real()) + std::abs(v.imag());
            if (norm > best) {
                pivot = i;
                best = norm;
            }
        }
        if (best == 0) return false;
        Cx* row = &a[k * n];
        if (pivot != k) {
            std::swap_ranges(row, row + n, &a[pivot * n]);
            std::swap(order[k], order[pivot]);
        }
        upper.clear();
        for (Int j = k + 1; j < n; ++j) if (row[j] != Cx{}) upper.push_back(j);
        for (Int i = k + 1; i < n; ++i) {
            Cx* dst = &a[i * n];
            if (dst[k] == Cx{}) continue;
            Cx multiplier = dst[k] /= row[k];
            for (Int j : upper) dst[j] -= product(multiplier, row[j]);
        }
    }
    offsets.resize(n + 1);
    diagonal.resize(n);
    off_diagonal.clear();
    for (Int k = 0; k < n; ++k) {
        offsets[k] = static_cast<Int>(off_diagonal.size());
        const Cx* row = &a[k * n];
        for (Int j = 0; j < n; ++j) {
            if (j != k && row[j] != Cx{}) off_diagonal.push_back({j, row[j]});
        }
        diagonal[k] = 1.0 / row[k];
    }
    offsets[n] = static_cast<Int>(off_diagonal.size());
    return true;
}

void DenseLU::solve(const Cx* b, Cx* x, Cx* work, Trans trans) const {
    const Int n = size;
    const bool tr = trans != normal, cj = trans == hermitian;
    if (n == 2) {
        // Capture both entries before writing. SparseLU solves in place.
        if (tr) {
            Cx first = product(cj ? std::conj(b[0]) : b[0], inv0);
            Cx last = product((cj ? std::conj(b[1]) : b[1]) - product(u01, first), inv1);
            first -= product(l10, last);
            x[swapped] = cj ? std::conj(first) : first;
            x[!swapped] = cj ? std::conj(last) : last;
        } else {
            const Cx first = b[swapped];
            const Cx last = product(b[!swapped] - product(l10, first), inv1);
            x[0] = product(first - product(u01, last), inv0);
            x[1] = last;
        }
        return;
    }
    for (Int k = 0; k < n; ++k) {
        Cx v = tr ? (cj ? std::conj(b[k]) : b[k]) : b[order[k]];
        if (tr) work[k] = v;
        else {
            for (Int j = offsets[k]; j < offsets[k + 1] && off_diagonal[j].column < k; ++j) {
                const auto [c, entry] = off_diagonal[j];
                v -= product(entry, work[c]);
            }
            work[k] = v;
        }
    }
    if (tr) {
        for (Int k = 0; k < n; ++k) {
            const Cx v = work[k] = product(work[k], diagonal[k]);
            for (Int j = offsets[k + 1]; j-- > offsets[k] && off_diagonal[j].column > k;) {
                const auto [c, entry] = off_diagonal[j];
                work[c] -= product(entry, v);
            }
        }
        for (Int k = n; k-- > 0;) {
            for (Int j = offsets[k]; j < offsets[k + 1] && off_diagonal[j].column < k; ++j) {
                const auto [c, entry] = off_diagonal[j];
                work[c] -= product(entry, work[k]);
            }
            x[order[k]] = cj ? std::conj(work[k]) : work[k];
        }
    } else {
        for (Int k = n; k-- > 0;) {
            Cx v = work[k];
            for (Int j = offsets[k + 1]; j-- > offsets[k] && off_diagonal[j].column > k;) {
                const auto [c, entry] = off_diagonal[j];
                v -= product(entry, work[c]);
            }
            work[k] = product(v, diagonal[k]);
        }
        std::copy_n(work, n, x);
    }
}
}

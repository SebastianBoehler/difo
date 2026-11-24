#pragma once
#include "abi.h"

namespace difo {
enum Trans { normal, transpose, hermitian };
struct Position { Int row, col; };

struct Pattern {
    Int size;
    std::vector<Position> entries;

private:
    struct Term { Int slot, column; };
    struct Rows {
        std::vector<Int> offsets;
        std::vector<Term> terms;
        Rows(Int size, const std::vector<Position>& entries, bool transposed);
    };
    Rows rows, columns;

public:
    Pattern(Int n, const std::vector<Int>& flat, Int width);
    void multiply(const Vec& values, const Cx* x, Cx* y, Trans trans = normal) const;
    // rhs - A (x + x_low) with A x carried in double-double; x_low may be null.
    void residual(const Vec& values, const Cx* x, const Cx* x_low, const Cx* rhs, Cx* result,
                  Trans trans) const;
    void add_outer(Vec& dest, const Cx* x, const Cx* y, double scale, bool conj = false) const;
};

// sum Re(conj(a_i) b_i), accumulated in double-double and rounded once.
double real_dot(const Cx* a, const Cx* b, Int n);

// Dense partial pivoting, used for the carrier, the sparse LU root and unstable sparse pivots.
struct DenseLU {
    Int size = 0;
    struct Entry { Int column; Cx value; };
    std::vector<Int> order, offsets;
    std::vector<Entry> off_diagonal;
    Vec diagonal;
    bool factor(Int n, Vec& matrix);
    void solve(const Cx* b, Cx* x, Cx* work, Trans trans = normal) const;
};

class SparseLU {
    struct Edge { Int index, slot; };
    struct Update { Int slot, lower, upper; };
    struct Step {
        Int diag;
        std::vector<Edge> lower, upper;
        std::vector<Update> updates;
    };
    Int n, root;
    std::vector<Step> steps;
    std::vector<Int> order, source_slots, root_slots;
    Int slots;

public:
    struct Factor {
        Vec original, values, inverse_diagonal;
        DenseLU dense;
        bool full_dense = false;
    };

    explicit SparseLU(const Pattern& pattern);
    std::size_t factor_bytes() const;
    void factor(const Pattern& pattern, Factor& f, Vec& matrix) const;
    void solve(const Pattern& pattern, const Factor& f, const Cx* b, Cx* x,
               Vec& work, Trans trans = normal) const;
private:
    void triangular(const Factor& f, const Cx* b, Cx* x, Cx* work, Trans trans) const;
};
}

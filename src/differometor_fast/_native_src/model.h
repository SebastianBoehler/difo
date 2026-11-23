#pragma once
#include "entries.h"
#include "linalg.h"

#include <mutex>

namespace dff {
class Model {
    struct Carrier {
        Vec p, values, solution;
        DenseLU lu;
    };
    struct Signal {
        Vec p, pre, solution, selectors, mvals, weights, covariance;
        std::vector<double> noise;
        SparseLU::Factor factor;
    };
    struct Workspace {
        Tape tape;
        Vec rhs, x, y, residual, work, grad_row;
        Vec carrier_ct, signal_ct, matrix_ct, noise_ct, selector_ct;
        Vec signal_const_ct, noise_const_ct, carrier_bar;
    };

    const Int np, nc, ns, nd, nc_rows, ns_rows, sweep_rows;
    const double noise_scale;
    const bool share_entries;
    std::vector<Program> programs;
    Entries carrier_entries, signal_entries, noise_entries;
    std::vector<Int> carrier_changing, signal_changing, placements, phases;
    std::vector<Int> signal_rhs, carrier_matrix, signal_matrix;
    Vec carrier_values, signal_values, carrier_base, signal_base, noise_base, selectors;
    Pattern a, s, m;
    SparseLU signal_lu;
    std::vector<unsigned char> signal_conj;
    std::vector<Carrier> carriers;
    std::vector<Signal> signals;
    Vec key, phased_selectors, phase_values, signal_const, noise_const;
    bool valid = false, cached_complex = false;
    Workspace scratch;
    std::mutex mutex;

    void run(const Cx* p, bool cx);
    void run_carrier(Carrier& state, const Cx* p, Int row, bool cx);
    void run_signal(Signal& st, const Carrier& carrier, Int row, bool cx);
    void solve_carrier(const Carrier& st, const Cx* rhs, Cx* x, Trans trans = normal);
    void reverse(const Cx* ct_c, const Cx* ct_sig, const double* ct_noise, Cx* p_bar, bool cx);
    void reverse_carrier(const Carrier& st, const Cx* c_bar, Cx* p_bar, bool cx);
    void reverse_signal(const Signal& st, const Carrier& cst, const Cx* ct_sig,
                        const double* ct_noise, Cx* c_bar, Int row);
    void signal_parameters(Signal& st, const Carrier& cst, Int row, bool cx) const;

public:
    explicit Model(const ModelSpec& spec);
    void forward(int batch, bool cx, const Cx* p, Cx* carrier, Cx* signal, double* noise);
    void backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                  const double* ct_noise, Cx* gradient);
};
}

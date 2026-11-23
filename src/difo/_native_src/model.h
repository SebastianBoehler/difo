#pragma once
#include "entries.h"
#include "linalg.h"

#include <mutex>

namespace difo {
class Model {
    struct Carrier {
        Vec p, values, solution, selectors;
        DenseLU lu;
    };
    struct Signal {
        Vec pre, solution, mvals, weights, covariance;
        std::vector<double> noise;
        SparseLU::Factor factor;
    };
    struct Workspace {
        Tape tape;
        Vec rhs, x, y, residual, work, grad_row, parameters, entries, dense_matrix;
        Vec carrier_ct, signal_ct, matrix_ct, noise_ct, selector_ct;
        Vec signal_const_ct, noise_const_ct, carrier_bar;
        Entries::Hoisted signal_parts, noise_parts;  // of the design in run() or reverse()
    };
    struct State {
        std::vector<Carrier> carriers;
        std::vector<Signal> signals;
        Vec key, phased_selectors, phase_values, signal_const, noise_const;
        bool valid = false, complex = false;

        bool matches(const Cx* p, Int size, bool cx) const;
        std::size_t bytes() const;
    };
    struct Lane {
        State state;
        Workspace scratch;
    };
    struct CachedBatch {
        const Model* owner = nullptr;
        int batch = 0;
        std::vector<Lane> lanes;
        std::vector<std::vector<State>> slices;
    };

    static std::mutex cache_mutex;
    static CachedBatch recent_batch;
    CachedBatch take_cached_batch(int batch, int workers) const;
    static void store_cached_batch(CachedBatch cache);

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
    Lane single;
    std::mutex mutex;

    void run(State& state, Workspace& scratch, const Cx* p, bool cx) const;
    void run_carrier(const State& state, Workspace& scratch, Carrier& st,
                     const Cx* p, Int row, bool cx) const;
    void run_signal(const State& state, Workspace& scratch, Signal& st,
                    const Carrier& carrier, Int row, bool cx) const;
    void solve_carrier(Workspace& scratch, const Carrier& st, const Cx* rhs, Cx* x,
                       Trans trans = normal) const;
    void reverse(const State& st, Workspace& w, const Cx* ct_c, const Cx* ct_sig,
                 const double* ct_noise, Cx* p_bar, bool cx) const;
    void reverse_carrier(Workspace& w, const Carrier& st, const Cx* c_bar, Cx* p_bar, bool cx) const;
    void reverse_signal(const State& state, Workspace& w, const Signal& st, const Carrier& cst,
                        const Cx* ct_sig, const double* ct_noise, Cx* c_bar, Int row) const;
    void signal_parameters(Vec& p, const Carrier& cst, Int row, bool cx) const;
    void copy_outputs(const State& state, Cx* carrier, Cx* signal, double* noise) const;

public:
    explicit Model(const ModelSpec& spec);
    ~Model();
    void forward(int batch, bool cx, const Cx* p, Cx* carrier, Cx* signal, double* noise,
                 bool retain = false);
    void backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                  const double* ct_noise, Cx* gradient);
};
}

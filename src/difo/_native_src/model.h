#pragma once
#include "entries.h"
#include "linalg.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <utility>

namespace difo {
#ifdef DIFO_PROFILE_PHASES
struct PhaseTimer {
    std::atomic<std::uint64_t>& target;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~PhaseTimer() {
        target.fetch_add(
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count()),
            std::memory_order_relaxed);
    }
};
#define DIFO_TIME(stat) PhaseTimer difo_timer_##stat{stat}
#else
#define DIFO_TIME(stat) ((void)0)
#endif
class Model {
    friend struct MetalScreen;
    friend struct MetalSweep;
    struct Coefficient { Int row, col, slot; bool conjugate; };
    std::vector<Coefficient> active_coefficients;
    struct AdjointSolutions {
        const Cx* signal;
        const Cx* noise;
        const Vec* tape;
        const std::vector<std::pair<Int, Int>>* spans;
        const Cx* const* detector_solutions = nullptr;
    };
    struct Carrier {
        Vec p, solution, selectors;
        SparseLU::Factor factor;
    };
    struct Signal {
        Vec pre, solution, mvals, weights;
        std::vector<double> noise;
        SparseLU::Factor factor;
    };
    struct Workspace {
        Tape tape;
        Vec rhs, x, y, work, grad_row, parameters, entries, dense_matrix;
        Vec carrier_ct, signal_ct, matrix_ct, noise_ct, selector_ct;
        Vec signal_const_ct, noise_const_ct, carrier_bar, carrier_grad;
        Vec loss_signal;
        std::vector<double> loss_noise;
        Signal streamed_signal;
        Carrier streamed_carrier;
        Entries::Hoisted signal_parts, noise_parts;  // of the design in run() or reverse()
    };
    struct State {
        std::vector<Carrier> carriers;
        std::vector<Signal> signals;
        Vec key, phased_selectors, phase_values, signal_const, noise_const;
        bool valid = false, complex = false, complete = false;

        bool matches(const Cx* p, Int size, bool cx) const;
        std::size_t bytes() const;
    };
    struct Lane {
        State state;
        Workspace scratch;
    };
    struct Readout {
        Int first, second, detector, start, end;
        double sum = 0;

        void cotangents(Workspace& w, const Signal& signal, const Carrier& carrier,
                        Cx* c_bar, Int nc, Int ns, Int nd, Int rows);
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
    std::vector<Int> carrier_rhs, signal_rhs, carrier_matrix, signal_matrix;
    Vec carrier_values, signal_values, carrier_base, signal_base, noise_base, selectors;
    Pattern a, s, m;
    SparseLU carrier_lu, signal_lu;
    std::vector<unsigned char> signal_conj;
    Lane single;
    Vec streamed_carrier_output, streamed_signal_output;
    std::vector<double> streamed_noise_output;
    std::mutex mutex;
    mutable std::atomic<std::uint64_t> stat_forward{0}, stat_backward{0}, stat_sensitivity{0};
    mutable std::atomic<std::uint64_t> stat_carrier_refine{0}, stat_signal_refine{0}, stat_dense{0};
    mutable std::atomic<std::uint64_t> stat_entries_ns{0}, stat_factor_ns{0}, stat_solve_ns{0};
    mutable std::atomic<std::uint64_t> stat_noise_ns{0}, stat_adjoint_ns{0};
    mutable std::atomic<Int> stat_last_workers{1};

    std::size_t sweep_state_bytes() const;
    void prepare(State& state, const Cx* p) const;
    void prepare_entries(State& state, Workspace& w, const Carrier& carrier, bool cx) const;
    void run(State& state, Workspace& scratch, const Cx* p, bool cx) const;
    void stream(Lane& lane, const Cx* p, bool cx, Cx* carrier, Cx* signal, double* noise,
                Int start, Int end) const;
    void stream_single(const Cx* p, bool cx, Cx* carrier, Cx* signal, double* noise, int workers);
    int sweep_workers() const;
    void run_carrier(const State& state, Workspace& scratch, Carrier& st,
                     const Cx* p, Int row, bool cx) const;
    void assemble_signal(const State& state, Workspace& scratch, Signal& st,
                         const Carrier& carrier, Int row, bool cx) const;
    void noise_rhs(const Signal& st, const Cx* weights, double scale, Cx* rhs, Cx* work) const;
    void run_signal(const State& state, Workspace& scratch, Signal& st,
                    const Carrier& carrier, Int row, bool cx) const;
    void reverse(const State& st, Workspace& w, const Cx* ct_c, const Cx* ct_sig,
                 const double* ct_noise, Cx* p_bar, bool cx, const Cx* stream = nullptr,
                 Readout* readout = nullptr, const AdjointSolutions* solved = nullptr) const;
    void prepare_stream(Lane& lane, const Cx* p, bool cx, Int start) const;
    void reverse_stream(Lane& lane, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                        const double* ct_noise, Cx* p_bar, bool cx) const;
    void reverse_carrier(Workspace& w, const Carrier& st, const Cx* c_bar, Cx* p_bar, bool cx) const;
    void solve_entries(Workspace& w, const Signal& st, const Cx* ct_sig, const double* ct_noise, Int stride,
                       const AdjointSolutions* solved) const;
    void solved_entries(Workspace& w, const Signal& st, const AdjointSolutions& solved, double t) const;
    void reverse_signal(const State& state, Workspace& w, const Signal& st, const Carrier& cst,
                        const Cx* ct_sig, const double* ct_noise, Cx* c_bar, Int stride,
                        const AdjointSolutions* solved = nullptr) const;
    void signal_parameters(Vec& p, const Carrier& cst, Int row, bool cx) const;
    void copy_outputs(const State& state, Cx* carrier, Cx* signal, double* noise) const;
    void copy_carrier(const Carrier& carrier, Int row, Cx* out) const;
    void copy_signal(const Signal& signal, Int row, Cx* out, double* noise) const;
    double run_sensitivity(Lane& lane, const Cx* p, bool cx, Readout readout, Cx* gradient) const;

public:
    explicit Model(const ModelSpec& spec);
    ~Model();
    void forward(int batch, bool cx, const Cx* p, Cx* carrier, Cx* signal, double* noise,
                 bool retain, bool bounded);
    void backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                  const double* ct_noise, Cx* gradient, bool bounded);
    void sensitivity(int batch, bool cx, const Cx* p, Int first, Int second, Int detector,
                     double* values, Cx* gradients);
    DifoStats stats() const;
};
}

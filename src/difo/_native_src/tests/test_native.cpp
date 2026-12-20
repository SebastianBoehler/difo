#include "abi.h"
#include "arithmetic.h"
#include "entries.h"
#include "linalg.h"
#include "model.h"
#include "workers.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

void test_arithmetic() {
    using namespace difo;
    const Cx a(1.5, -2.25), b(-0.75, 4.0);
    const Cx p = product(a, b);
    check(std::abs(p - (a * b)) < 1e-15, "complex product");

    const double eps = std::ldexp(1.0, -27);
    DdReal dot;
    dot.add_prod(1.0 + eps, 1.0 - eps);
    dot.add_prod(-1.0, 1.0);
    const double want = -(eps * eps);
    check(std::abs(dot.value() - want) <= 1e-30, "DdReal cancellation");
}

void test_dense_and_sparse_lu() {
    using namespace difo;
    // DenseLU 3x3 with row swap and complex entries
    DenseLU dense;
    Vec a{
        {0.0, 0.0}, {2.0, 1.0}, {1.0, 0.0},
        {4.0, -1.0}, {1.0, 0.0}, {0.5, 0.5},
        {1.0, 1.0}, {0.0, 2.0}, {3.0, -1.0},
    };
    const Vec a_copy = a;
    check(dense.factor(3, a), "DenseLU factor");
    const Cx rhs[3] = {{1.0, -1.0}, {2.5, 0.5}, {-1.0, 3.0}};
    Cx x[3]{}, work[6]{};
    dense.solve(rhs, x, work, normal);
    for (Int r = 0; r < 3; ++r) {
        Cx ax{};
        for (Int c = 0; c < 3; ++c) ax += product(a_copy[r * 3 + c], x[c]);
        check(std::abs(ax - rhs[r]) < 1e-13, "DenseLU solve normal");
    }
    dense.solve(rhs, x, work, hermitian);
    for (Int c = 0; c < 3; ++c) {
        Cx ahx{};
        for (Int r = 0; r < 3; ++r) ahx += product(std::conj(a_copy[r * 3 + c]), x[r]);
        check(std::abs(ahx - rhs[c]) < 1e-13, "DenseLU solve hermitian");
    }
    // The two-row root solves in place, with or without a pivot.
    Pattern root(2, {0, 1, 2, 3}, 2);
    for (double pivot : {0.0, 4.0}) {
        Vec matrix{{pivot, 0.0}, {1.0, 2.0}, {1.0, -0.25}, {3.0, 0.5}};
        const Vec original = matrix;
        check(dense.factor(2, matrix), "two-row factor");
        for (Trans mode : {normal, transpose, hermitian}) {
            Cx solution[2]{rhs[0], rhs[1]}, product_rhs[2]{};
            dense.solve(solution, solution, work, mode);
            root.multiply(original, solution, product_rhs, mode);
            for (Int j = 0; j < 2; ++j)
                check(std::abs(product_rhs[j] - rhs[j]) < 1e-13, "in-place two-row solve");
        }
    }
    Vec singular(4, Cx{});
    check(!dense.factor(2, singular), "DenseLU singular");

    // SparseLU 3x3 well-conditioned + 2x2 catastrophic cancellation
    Pattern p3(3, {0, 1, 3, 4, 5, 7, 8}, 3);
    SparseLU lu3(p3);
    SparseLU::Factor f3;
    f3.original = {
        {1.0, 0.0}, {0.2, 0.1},
        {0.1, -0.2}, {1.0, 0.0}, {0.3, 0.0},
        {0.2, 0.4}, {1.0, -0.5},
    };
    Vec mat;
    lu3.factor(p3, f3, mat);
    const Cx b3[3] = {{1.0, 0.0}, {0.0, 1.0}, {2.0, -1.0}};
    Cx x3[3]{};
    Vec scratch3;
    lu3.solve(p3, f3, b3, x3, scratch3, normal);
    Cx res3[3]{};
    p3.residual(f3.original, x3, nullptr, b3, res3, normal);
    for (int i = 0; i < 3; ++i) check(std::abs(res3[i]) < 1e-14, "SparseLU 3x3 residual");

    // 2x2 cancellation matrix: [1+eps, 1; 1, 1] x = [2+eps; 2], exact x = [1; 1]
    const double eps = std::ldexp(1.0, -27);
    Pattern p2(2, {0, 1, 2, 3}, 2);
    SparseLU lu2(p2);
    SparseLU::Factor f2;
    f2.original = {Cx(1.0 + eps, 0.0), Cx(1.0, 0.0), Cx(1.0, 0.0), Cx(1.0, 0.0)};
    lu2.factor(p2, f2, mat);
    const Cx b2[2] = {Cx(2.0 + eps, 0.0), Cx(2.0, 0.0)};
    Cx x2[2]{};
    lu2.solve(p2, f2, b2, x2, scratch3, normal);
    check(std::abs(x2[0] - Cx(1.0, 0.0)) < 1e-13 && std::abs(x2[1] - Cx(1.0, 0.0)) < 1e-13,
          "SparseLU 2^-27 cancellation");

    // With unit first pivot, (1+eps)*(1-eps) rounds to one on every
    // platform. A genuinely singular matrix must still be rejected.
    Vec rank_one{1, 2, 2, 4};
    check(!dense.factor(2, rank_one), "DenseLU nonzero singular");
    f2.original = {1, 1 + eps, 1 - eps, 1};
    lu2.factor(p2, f2, mat);
    const Cx cancel_rhs[2] = {2 + eps, 2 - eps};
    lu2.solve(p2, f2, cancel_rhs, x2, scratch3, normal);
    check(std::abs(x2[0] - Cx(1)) < 1e-13 && std::abs(x2[1] - Cx(1)) < 1e-13,
          "SparseLU rounded zero pivot");

    // Determinant -t^2. The rounded second pivot gives a slowly converging
    // correction for t=2^-27 and a misleading initial rate for t=13*2^-30.
    for (double t : {eps, 13 * 0x1p-30}) {
        f2.original = {1 + t, 1, 1, 1 - t};
        lu2.factor(p2, f2, mat);
        const Cx rhs2[2] = {2 + t, 2 - t};
        for (auto trans : {normal, transpose, hermitian}) {
            lu2.solve(p2, f2, rhs2, x2, scratch3, trans);
            check(std::abs(x2[0] - Cx(1)) < 1e-13 && std::abs(x2[1] - Cx(1)) < 1e-13,
                  "SparseLU slow refinement");
        }
    }
}

void test_all_program_ops() {
    using namespace difo;
    std::vector<Instruction> code = {
        {Op::input, 0, -1, 0, {}},             // 0: x0
        {Op::input, 1, -1, 0, {}},             // 1: x1
        {Op::literal, -1, -1, 0, {0.25, 0.0}}, // 2: c
        {Op::add, 0, 1, 0, {}},                // 3: x0 + x1
        {Op::sub, 0, 1, 0, {}},                // 4: x0 - x1
        {Op::mul, 3, 4, 0, {}},                // 5
        {Op::div, 5, 2, 0, {}},                // 6
        {Op::neg, 6, -1, 0, {}},               // 7
        {Op::square, 0, -1, 0, {}},            // 8
        {Op::cosine, 0, -1, 0, {}},            // 9
        {Op::sine, 0, -1, 0, {}},              // 10
        {Op::exp, 1, -1, 0, {}},               // 11: real/complex exp
        {Op::sqrt, 8, -1, 0, {}},              // 12
        {Op::conjugate, 0, -1, 0, {}},         // 13
        {Op::projection, 2, -1, 0, {}},        // 14: sqrt(1 - c^2)
        {Op::cosh, 1, -1, 0, {}},              // 15
        {Op::sinh, 1, -1, 0, {}},              // 16
        {Op::add, 9, 10, 0, {}},               // 17
        {Op::add, 11, 12, 0, {}},              // 18
        {Op::add, 15, 16, 0, {}},              // 19
        {Op::add, 17, 18, 0, {}},              // 20
        {Op::add, 20, 19, 0, {}},              // 21
        {Op::add, 21, 7, 0, {}},               // 22
        {Op::add, 22, 13, 0, {}},              // 23
        {Op::add, 23, 14, 0, {}},              // 24
    };
    ProgramSpec spec{{code.data(), code.size()}, {24, 14, 13, -1}};
    Program prog(spec);
    const Int inputs[2] = {0, 1};
    const std::array<Cx, 4> ct{Cx{1.0, 0.0}, Cx{0.0, 0.0}, Cx{0.0, 0.0}, Cx{0.0, 0.0}};
    const std::array<bool, 4> sel{true, false, false, false};

    for (bool cx : {false, true}) {
        Cx p[2] = {cx ? Cx(0.4, 0.15) : Cx(0.4, 0.0), cx ? Cx(-0.2, 0.1) : Cx(-0.2, 0.0)};
        Tape tape;
        prog.evaluate(inputs, p, cx, tape);
        const Cx out0 = tape.values[24];
        check(std::isfinite(out0.real()) && std::isfinite(out0.imag()), "Program op forward finite");
        Cx pbar[2]{};
        prog.adjoint(inputs, ct, sel, pbar, cx, tape);
        const double h = 1e-6;
        for (int idx = 0; idx < 2; ++idx) {
            Cx pp[2] = {p[0], p[1]}, pm[2] = {p[0], p[1]};
            pp[idx] += Cx(h, 0.0);
            pm[idx] -= Cx(h, 0.0);
            Tape tp, tm;
            prog.evaluate(inputs, pp, cx, tp);
            prog.evaluate(inputs, pm, cx, tm);
            const double fd_re = (tp.values[24].real() - tm.values[24].real()) / (2.0 * h);
            check(std::abs(pbar[idx].real() - fd_re) < 1e-6, "Program op adjoint real");
        }
    }

    // Branch cut test on projection for real a > 1 under cx=true
    std::vector<Instruction> pcode = {{Op::input, 0, -1, 0, {}}, {Op::projection, 0, -1, 0, {}}};
    ProgramSpec pspec{{pcode.data(), pcode.size()}, {1, -1, -1, -1}};
    Program pprog(pspec);
    const Int pin[1] = {0};
    Cx px[1] = {Cx(2.0, 0.0)};
    Tape ptape;
    pprog.evaluate(pin, px, true, ptape);
    // std::sqrt((1 - 2) * (1 + 2)) = std::sqrt(-3) = +i*sqrt(3); projection conjugates when a > 1 real => -i*sqrt(3)
    check(ptape.values[1].imag() < -1.7, "Program projection branch cut");
}

void test_model_sensitivity_dark_cancellation() {
    using namespace difo;
    // Minimal 2-carrier, 4-signal system exercising ABI, forward, backward, sensitivity & stats
    // Carrier: diag(1, 1) c = [1, 1 + 1e-11]
    // Signal: upper diag(1, 1) and lower diag(1, 1), rhs = [1, 1, 0, 0]
    // Noise: diag(1, 1, 1, 1) -> noise = sqrt(2 * 1 * |sel|^2)
    // Balanced readout (first=0, second=1): demodulated difference cancels cleanly via DdReal
    const std::uint64_t want_abi = (std::uint64_t(DIFO_ABI_MAJOR) << 32) | std::uint64_t(sizeof(ModelSpec));
    check(difo_abi_version() == want_abi, "difo_abi_version matches ModelSpec");

    const std::vector<Int> zero_evals, zero_inputs, zero_bindings;
    EntrySpec empty{{zero_evals.data(), 0}, {zero_inputs.data(), 0}, {zero_bindings.data(), 0}, 0};
    const std::vector<Int> cci{0}, sci{0};
    const std::vector<Cx> ccv{{1.0, 0.0}}, scv{{10.0, 0.0}};
    // 2x3 row stride: (0,0)=0, rhs[0]=(0,2)=2, (1,1)=4, rhs[1]=(1,2)=5
    const std::vector<Int> cpositions{0, 2, 4, 5};
    const std::vector<Cx> carrier_base{{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0 + 1e-11, 0.0}};
    std::vector<Int> spositions;
    std::vector<Cx> signal_base;
    for (Int i = 0; i < 4; ++i) {
        spositions.push_back(i * 5 + i);
        signal_base.push_back({1.0, 0.0});
    }
    spositions.push_back(0 * 5 + 4);
    signal_base.push_back({1.0, 0.0});
    spositions.push_back(1 * 5 + 4);
    signal_base.push_back({1.0, 0.0});
    const std::vector<Int> npositions{0, 5, 10, 15};
    const std::vector<Cx> noise_base(4, Cx{1.0, 0.0});
    const std::vector<Cx> selectors{{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
    const std::vector<Int> placements, phases;

    ModelSpec spec{};
    spec.parameters = 1;
    spec.carrier_size = 2;
    spec.signal_size = 4;
    spec.detector_count = 1;
    spec.carrier_rows = 1;
    spec.signal_rows = 1;
    spec.noise_scale = 1.0;
    spec.programs = {nullptr, 0};
    spec.carrier_entries = empty;
    spec.signal_entries = empty;
    spec.noise_entries = empty;
    spec.carrier_changing = {cci.data(), cci.size()};
    spec.signal_changing = {sci.data(), sci.size()};
    spec.carrier_values = {ccv.data(), ccv.size()};
    spec.signal_values = {scv.data(), scv.size()};
    spec.carrier_positions = {cpositions.data(), cpositions.size()};
    spec.signal_positions = {spositions.data(), spositions.size()};
    spec.noise_positions = {npositions.data(), npositions.size()};
    spec.carrier_base = {carrier_base.data(), carrier_base.size()};
    spec.signal_base = {signal_base.data(), signal_base.size()};
    spec.noise_base = {noise_base.data(), noise_base.size()};
    spec.selectors = {selectors.data(), selectors.size()};
    spec.placements = {placements.data(), 0};
    spec.phases = {phases.data(), 0};

    void* ctx = difo_create(&spec);
    check(ctx != nullptr, "difo_create minimal model");
    Cx p[1] = {{0.0, 0.0}};
    Cx c_out[2]{}, s_out[4]{};
    double n_out[1]{};
    check(difo_run_forward(ctx, 1, false, p, c_out, s_out, n_out, true, true) == 0, "difo_run_forward");
    double sens_val = 0.0;
    Cx sens_grad[1]{};
    check(difo_sensitivity(ctx, 1, false, p, 0, 1, 0, &sens_val, sens_grad) == 0, "difo_sensitivity");
    // transfer = (1 - (1 + 1e-11)) = -1e-11 => |transfer| = 1e-11; noise = sqrt(2 * sum(|c|^2)) ~ sqrt(4) = 2
    check(std::isfinite(sens_val) && std::abs(sens_val - std::log(n_out[0] / 1e-11)) < 1e-4,
          "sensitivity balanced homodyne dark cancellation");
    DifoStats stats{};
    check(difo_last_stats(ctx, &stats) == 0 && stats.forward_calls >= 1 && stats.sensitivity_calls >= 1,
          "difo_last_stats");
    difo_destroy(ctx);
}

void test_workers() {
    difo_set_worker_limit(8);
    check(difo::batch_workers(8) >= 1, "batch_workers");
    for (int round = 0; round < 10; ++round) {
        std::atomic<int> count{0};
        difo::run_workers(8, [&](int idx) {
            count.fetch_add(idx + 1, std::memory_order_relaxed);
        });
        check(count.load() == 36, "run_workers sum");
    }
    bool caught = false;
    try {
        difo::run_workers(4, [&](int idx) {
            if (idx == 2) throw std::runtime_error("worker boom");
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught, "run_workers exception propagation");
}
}  // namespace

void test_entry_columns();

int main() {
    test_arithmetic();
    test_dense_and_sparse_lu();
    test_all_program_ops();
    test_entry_columns();
    test_model_sensitivity_dark_cancellation();
    test_workers();
    if (failures) {
        std::fprintf(stderr, "Total C++ test failures: %d\n", failures);
        return 1;
    }
    std::printf("C++ native unit tests passed\n");
    return 0;
}

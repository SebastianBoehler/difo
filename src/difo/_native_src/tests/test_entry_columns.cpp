#include "entries.h"

#include <stdexcept>

// Two components share the instruction stream and a third uses a different
// output mask. The exponential feeds both operands of the final product.
// Outputs 0 and 1 alias, and several slots contribute to the same output.
void test_entry_columns() {
    using namespace difo;
    const Instruction code[] = {
        {Op::input, 0, -1, 0, {}},
        {Op::input, 1, -1, 0, {}},
        {Op::square, 1, -1, 0, {}},
        {Op::mul, 0, 2, 0, {}},
        {Op::exp, 3, -1, 0, {}},
        {Op::mul, 4, 4, 0, {}},
    };
    const std::vector<Program> programs{Program({{code, 6}, {5, 5, 3, -1}})};
    const Int rows[] = {0, 0, 3, 1, 0, 3, 1, 1, 0, 4, 3, 1};
    const Int inputs[] = {0, 1, 0, 2, 0, 3};
    const Int bindings[] = {0, 0, 1, 1, 2, 0, 3, 2, 4, 0, 5, 1, 6, 0};
    Entries scalar({{rows, 12}, {inputs, 6}, {bindings, 14}, 2});
    scalar.hoist(programs, {0});
    auto columns = scalar;
    columns.arrange_columns(programs);

    const Vec seeds{0.25, 0.125, -0.5, 3.0, -0.25, 1.0, 0.75};
    auto evaluate = [&](const Entries& entries) {
        Tape tape;
        Entries::Hoisted h;
        Vec params{0.0, {0.5, -0.25}, -0.25, {0.75, 0.125}}, grad(4), values(7), fixed;
        entries.fill_tapes(programs, params.data(), true, h);
        h.reset_adjoint();
        Vec result;
        for (double frequency : {0.25, -0.5, 1.0}) {
            params[0] = frequency;
            entries.evaluate(programs, params.data(), true, values, tape, &fixed, false, &h);
            result.insert(result.end(), values.begin(), values.end());
            entries.adjoint(programs, params.data(), true, seeds, grad.data(), tape, streamed_entries, &h);
        }
        entries.adjoint_held(programs, true, grad.data(), h);
        result.insert(result.end(), grad.begin(), grad.end());
        return result;
    };
    if (evaluate(scalar) != evaluate(columns))
        throw std::runtime_error("Column tape changed swept outputs or accumulated derivatives");
}

#include "entries.h"

#include <algorithm>
#include <cmath>

namespace dff {
Program::Program(const ProgramSpec& spec) : code(spec.code.copy()) {
    std::copy_n(spec.outputs, 4, outputs.begin());
    for (Int kind = 0; kind < 2; ++kind) {
        auto& types = complex[kind];
        types.reserve(code.size());
        for (auto ins : code) {
            bool cx = false;
            if (ins.op == input) cx = kind;
            else if (ins.op == literal) cx = ins.is_complex;
            else cx = types[ins.left] || (ins.right >= 0 && types[ins.right]);
            types.push_back(cx);
        }
    }
}

void Program::evaluate(const Int* inputs, const Cx* p, bool cx, Tape& tape) const {
    auto& v = tape.values;
    const auto& types = complex[cx];
    v.resize(code.size());
    for (std::size_t i = 0; i < code.size(); ++i) {
        const auto [op, l, r, is_complex, val] = code[i];
        if (op == input) {
            v[i] = p[inputs[l]];
            continue;
        }
        if (op == literal) {
            v[i] = val;
            continue;
        }
        const Cx x = v[l], y = r < 0 ? Cx{} : v[r];
        const double a = x.real(), b = y.real();
        const bool c = types[i];
        switch (op) {
        case add: v[i] = c ? x + y : Cx(a + b); break;
        case sub: v[i] = c ? x - y : Cx(a - b); break;
        case mul: v[i] = c ? x * y : Cx(a * b); break;
        case div: v[i] = c ? (types[r] ? x / y : x / b) : Cx(a / b); break;
        case neg: v[i] = c ? -x : Cx(-a); break;
        case square: v[i] = c ? x * x : Cx(a * a); break;
        case cosine: v[i] = c ? std::cos(x) : Cx(std::cos(a)); break;
        case sine: v[i] = c ? std::sin(x) : Cx(std::sin(a)); break;
        case exp: v[i] = c ? std::exp(x) : Cx(std::exp(a)); break;
        case sqrt: v[i] = c ? std::sqrt(x) : Cx(std::sqrt(a)); break;
        case conjugate: v[i] = c ? std::conj(x) : x; break;
        case cosh: v[i] = c ? std::cosh(x) : Cx(std::cosh(a)); break;
        case sinh: v[i] = c ? std::sinh(x) : Cx(std::sinh(a)); break;
        case projection:
            v[i] = c ? std::sqrt((1.0 - x) * (1.0 + x)) : Cx(std::sqrt((1 - a) * (1 + a)));
            if (c && a > 1 && x.imag() == 0) v[i] = std::conj(v[i]);
            break;
        }
    }
}

void Program::adjoint(const Int* inputs, const std::array<Cx, 4>& ct,
                      const std::array<bool, 4>& selected, Cx* p_bar, bool cx, Tape& tape) const {
    const auto& v = tape.values;
    const auto& types = complex[cx];
    tape.seeds.assign(code.size(), {});
    tape.active.assign(code.size(), 0);
    auto accumulate = [&](Int index, Cx x) {
        if (code[index].op != literal) {
            tape.seeds[index] += x;
            tape.active[index] = 1;
        }
    };
    for (int k = 0; k < 4; ++k) if (selected[k]) accumulate(outputs[k], ct[k]);
    for (std::size_t i = code.size(); i-- > 0;) {
        if (!tape.active[i]) continue;
        const auto [op, l, r, is_complex, val] = code[i];
        const Cx seed = tape.seeds[i], x = v[l], y = r < 0 ? Cx{} : v[r];
        const double a = x.real();
        const bool c = types[i];
        switch (op) {
        case input: p_bar[inputs[l]] += cx ? seed : Cx(seed.real()); break;
        case add: accumulate(l, seed); accumulate(r, seed); break;
        case sub: accumulate(l, seed); accumulate(r, -seed); break;
        case mul: accumulate(l, seed * y); accumulate(r, seed * x); break;
        case div:
            accumulate(l, types[r] ? seed / y : seed / y.real());
            if (code[r].op != literal) accumulate(r, -seed * (v[i] / y));
            break;
        case neg: accumulate(l, -seed); break;
        case square: accumulate(l, seed * (2.0 * x)); break;
        case cosine: accumulate(l, -seed * (c ? std::sin(x) : Cx(std::sin(a)))); break;
        case sine: accumulate(l, seed * (c ? std::cos(x) : Cx(std::cos(a)))); break;
        case exp: accumulate(l, seed * v[i]); break;
        case sqrt: accumulate(l, seed * (c ? 0.5 / v[i] : Cx(0.5 / v[i].real()))); break;
        case conjugate: accumulate(l, c ? std::conj(seed) : seed); break;
        case cosh: accumulate(l, seed * (c ? std::sinh(x) : Cx(std::sinh(a)))); break;
        case sinh: accumulate(l, seed * (c ? std::cosh(x) : Cx(std::cosh(a)))); break;
        case projection:
            accumulate(l, c ? (-x * seed) / std::sqrt(1.0 - x * x)
                            : (-a * seed) / std::sqrt(1.0 - a * a));
            break;
        }
    }
}

Entries::Entries(const EntrySpec& spec) : inputs(spec.inputs.copy()), width(spec.width) {
    for (std::size_t i = 0; i < spec.evaluations.size; i += 4) {
        const auto* p = spec.evaluations.data + i;
        evaluations.push_back({p[0], p[1], p[2], p[3] != 0});
    }
    for (std::size_t i = 0; i < spec.bindings.size; i += 2) {
        const auto* p = spec.bindings.data + i;
        bindings.push_back({p[0], p[1]});
    }
}

void Entries::evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                       Vec& values, Tape& tape, const Vec* constant, bool only_constant) const {
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if (only_constant && swept) continue;
        const auto& fn = programs[program];
        if (swept || !constant) fn.evaluate(inputs.data() + i * width, p, cx, tape);
        for (Int k = first; k < first + count; ++k) {
            const auto [slot, output] = bindings[k];
            values[slot] = !swept && constant ? (*constant)[slot] : tape.values[fn.outputs[output]];
        }
    }
}

void Entries::adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                      const Vec& ct, Cx* p_bar, Tape& tape,
                      EntrySubset subset) const {
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if ((subset == constant_entries && swept) || (subset == swept_entries && !swept)) continue;
        const auto* args = inputs.data() + i * width;
        const auto& fn = programs[program];
        std::array<Cx, 4> seeds{};
        std::array<bool, 4> selected{};
        for (Int k = first; k < first + count; ++k) {
            const auto [slot, output] = bindings[k];
            seeds[output] += ct[slot];
            selected[output] = true;
        }
        fn.evaluate(args, p, cx, tape);
        fn.adjoint(args, seeds, selected, p_bar, cx, tape);
    }
}
}

#include "entries.h"

#include <algorithm>
#include <cmath>

namespace difo {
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

namespace {
#if defined(__GNUC__) || defined(__clang__)
#define DIFO_INLINE inline __attribute__((always_inline))
#else
#define DIFO_INLINE inline
#endif

// Dispatch frequent opcodes once per group so the inner loops specialize.
template<class Apply>
DIFO_INLINE void dispatch(Int op, Apply apply) {
    switch (op) {
    case mul: apply(mul); break;
    case div: apply(div); break;
    case exp: apply(exp); break;
    case add: apply(add); break;
    case input: apply(input); break;
    default: apply(op);
    }
}

DIFO_INLINE void step(const Instruction& ins, std::size_t i, const Int* inputs, const Cx* p,
                     const std::vector<unsigned char>& types, Cx* v) {
    const Int op = ins.op, l = ins.left, r = ins.right;
    if (op == input) {
        v[i] = p[inputs[l]];
        return;
    }
    if (op == literal) {
        v[i] = ins.value;
        return;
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
    case exp:
        if (!c) v[i] = std::exp(a);
        else if (a == 0 && std::isfinite(x.imag())) v[i] = std::polar(1.0, x.imag());
        else v[i] = std::exp(x);
        break;
    case sqrt: v[i] = c ? std::sqrt(x) : Cx(std::sqrt(a)); break;
    case conjugate: v[i] = c ? std::conj(x) : x; break;
    case cosh: v[i] = c ? std::cosh(x) : Cx(std::cosh(a)); break;
    case sinh: v[i] = c ? std::sinh(x) : Cx(std::sinh(a)); break;
    case projection:
        v[i] = c ? std::sqrt((1.0 - x) * (1.0 + x)) : Cx(std::sqrt((1 - a) * (1 + a)));
        if (c && a > 1 && x.imag() == 0) v[i] = Cx(v[i].real(), -std::abs(v[i].imag()));
        break;
    }
}

// The reverse of step for instruction i with cotangent `seed`; accumulate(index, value) receives
// the cotangents of its operands.
template<class Accumulate>
DIFO_INLINE void pull(Int op, const std::vector<Instruction>& code, std::size_t i, Cx seed, const Int* inputs,
                     Cx* p_bar, bool cx, const std::vector<unsigned char>& types, const Cx* v,
                     Accumulate&& accumulate) {
    const Int l = code[i].left, r = code[i].right;
    if (op == input) {
        p_bar[inputs[l]] += cx ? seed : Cx(seed.real());
        return;
    }
    if (op == literal) return;
    const Cx x = v[l], y = r < 0 ? Cx{} : v[r];
    const double a = x.real();
    const bool c = types[i];
    switch (op) {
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

void Program::evaluate(const Int* inputs, const Cx* p, bool cx, Tape& tape) const {
    tape.values.resize(code.size());
    evaluate(inputs, p, cx, tape.values.data());
}

void Program::evaluate(const Int* inputs, const Cx* p, bool cx, Cx* v) const {
    const auto& types = complex[cx];
    for (std::size_t i = 0; i < code.size(); ++i) step(code[i], i, inputs, p, types, v);
}

void Entries::evaluate_groups(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& h) const {
    // Independent components share the instruction stream but keep separate tapes.
    for (const auto& group : groups) {
        const auto& fn = programs[group.program];
        for (Int i : group.part.forward) {
            auto apply = [&](Int op) {
                auto ins = fn.code[i];
                ins.op = op;
                for (Int row : group.rows)
                    step(ins, i, inputs.data() + row * width, p, fn.complex[cx], h.values.data() + tape_offset[row]);
            };
            dispatch(fn.code[i].op, apply);
        }
    }
}

void Program::adjoint(const Int* inputs, const std::array<Cx, 4>& ct,
                      const std::array<bool, 4>& selected, Cx* p_bar, bool cx, Tape& tape) const {
    const Cx* v = tape.values.data();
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
    for (std::size_t i = code.size(); i-- > 0;)
        if (tape.active[i]) pull(code[i].op, code, i, tape.seeds[i], inputs, p_bar, cx, types, v, accumulate);
}

void Entries::reverse_groups(const std::vector<Program>& programs, bool cx, Hoisted& h, Cx* p_bar) const {
    // Every moving input was overwritten by the sweep. Only fixed operands
    // receive derivatives, accumulated independently until adjoint_held.
    for (const auto& group : groups) {
        const auto& fn = programs[group.program];
        const auto& part = group.part;
        for (Int i : part.reverse) {
            const auto& ins = fn.code[i];
            if (ins.op == mul && part.differentiable[ins.left] != part.differentiable[ins.right]) {
                const bool left = part.differentiable[ins.left];
                const Int dest = left ? ins.left : ins.right;
                const Int factor = left ? ins.right : ins.left;
                for (Int row : group.rows) {
                    const auto offset = tape_offset[row];
                    auto* held = h.held.data() + offset;
                    held[dest] += held[i] * h.values[offset + factor];
                    held[i] = {};
                }
                continue;
            }
            dispatch(ins.op, [&](Int op) {
                for (Int row : group.rows) {
                    const auto offset = tape_offset[row];
                    auto* held = h.held.data() + offset;
                    auto accumulate = [&](Int index, Cx x) {
                        if (part.differentiable[index]) held[index] += x;
                    };
                    pull(op, fn.code, i, held[i], inputs.data() + row * width, p_bar, cx, fn.complex[cx],
                         h.values.data() + offset, accumulate);
                    held[i] = {};
                }
            });
        }
    }
}

void Program::adjoint_held(const Variant& part, const Int* inputs, Cx* p_bar, bool cx, const Cx* v,
                           Cx* held) const {
    auto accumulate = [&](Int index, Cx x) {
        if (part.differentiable[index]) held[index] += x;
    };
    for (Int i : part.fixed_reverse)
        pull(code[i].op, code, i, held[i], inputs, p_bar, cx, complex[cx], v, accumulate);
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

void Entries::fill_tapes(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& hoisted) const {
    hoisted.values.resize(tape_size);
    for (std::size_t i = 0; i < variant.size(); ++i)
        if (variant[i] >= 0)
            programs[evaluations[i].program].evaluate(inputs.data() + i * width, p, cx,
                                                      hoisted.values.data() + tape_offset[i]);
}

void Entries::evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                       Vec& values, Tape& tape, const Vec* constant, bool only_constant,
                       Hoisted* hoisted) const {
    const bool parts = hoisted && constant && !groups.empty();
    if (parts) evaluate_groups(programs, p, cx, *hoisted);
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if (only_constant ? swept : (constant && !swept)) continue;
        const auto& fn = programs[program];
        const Int* args = inputs.data() + i * width;
        const Cx* v = nullptr;
        if (swept && parts) {
            v = hoisted->values.data() + tape_offset[i];
        } else {
            fn.evaluate(args, p, cx, tape);
            v = tape.values.data();
        }
        for (Int k = first; k < first + count; ++k) {
            const auto [slot, output] = bindings[k];
            values[slot] = v[fn.outputs[output]];
        }
    }
}

void Entries::adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                      const Vec& ct, Cx* p_bar, Tape& tape,
                      EntrySubset subset, Hoisted* hoisted) const {
    const bool swept_only = subset == swept_entries || subset == streamed_entries;
    const bool parts = hoisted && swept_only && !groups.empty();
    // Streamed reverse immediately follows run_signal on this same row.
    if (parts && subset == swept_entries) evaluate_groups(programs, p, cx, *hoisted);
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if ((subset == constant_entries && swept) || (swept_only && !swept)) continue;
        const auto* args = inputs.data() + i * width;
        const auto& fn = programs[program];
        std::array<Cx, 4> seeds{};
        std::array<bool, 4> selected{};
        for (Int k = first; k < first + count; ++k) {
            const auto [slot, output] = bindings[k];
            seeds[output] += ct[slot];
            selected[output] = true;
        }
        if (parts) {
            const auto& part = groups[variant[i]].part;
            auto* held = hoisted->held.data() + tape_offset[i];
            for (Int k = 0; k < 4; ++k)
                if (selected[k] && part.differentiable[fn.outputs[k]]) held[fn.outputs[k]] += seeds[k];
        } else {
            fn.evaluate(args, p, cx, tape);
            fn.adjoint(args, seeds, selected, p_bar, cx, tape);
        }
    }
    if (parts) reverse_groups(programs, cx, *hoisted, p_bar);
}

void Entries::adjoint_held(const std::vector<Program>& programs, bool cx, Cx* p_bar, Hoisted& hoisted) const {
    for (std::size_t i = 0; i < variant.size(); ++i)
        if (variant[i] >= 0)
            programs[evaluations[i].program].adjoint_held(
                groups[variant[i]].part, inputs.data() + i * width, p_bar, cx,
                hoisted.values.data() + tape_offset[i], hoisted.held.data() + tape_offset[i]);
}
}

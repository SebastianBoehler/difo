#include "entries.h"

#include <algorithm>
#include <cmath>
#include <map>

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

// The reverse of step for instruction i with cotangent `seed`; accumulate(index, value) receives
// the cotangents of its operands.
template<class Accumulate>
DIFO_INLINE void pull(const std::vector<Instruction>& code, std::size_t i, Cx seed, const Int* inputs,
                     Cx* p_bar, bool cx, const std::vector<unsigned char>& types, const Cx* v,
                     Accumulate&& accumulate) {
    const Int op = code[i].op, l = code[i].left, r = code[i].right;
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

void Program::evaluate(const Variant& part, const Int* inputs, const Cx* p, bool cx, Cx* v) const {
    const auto& types = complex[cx];
    for (Int i : part.list) step(code[i], i, inputs, p, types, v);
}

Variant Program::variant(std::uint32_t input_mask) const {
    Variant part;
    part.moves.assign(code.size(), 0);
    for (std::size_t i = 0; i < code.size(); ++i) {
        const auto& ins = code[i];
        if (ins.op == input) part.moves[i] = ins.left < 32 && ((input_mask >> ins.left) & 1u);
        else if (ins.op != literal) part.moves[i] = part.moves[ins.left] || (ins.right >= 0 && part.moves[ins.right]);
        if (part.moves[i]) part.list.push_back(static_cast<Int>(i));
    }
    return part;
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
        if (tape.active[i]) pull(code, i, tape.seeds[i], inputs, p_bar, cx, types, v, accumulate);
}

void Program::adjoint(const Variant& part, const Int* inputs, const std::array<Cx, 4>& ct,
                      const std::array<bool, 4>& selected, Cx* p_bar, bool cx, const Cx* v, Tape& tape,
                      Cx* held, unsigned char* held_active) const {
    const auto& types = complex[cx];
    tape.seeds.resize(code.size());
    tape.active.resize(code.size());
    for (Int i : part.list) {
        tape.seeds[i] = {};
        tape.active[i] = 0;
    }
    auto accumulate = [&](Int index, Cx x) {
        if (code[index].op == literal) return;
        if (part.moves[index]) {
            tape.seeds[index] += x;
            tape.active[index] = 1;
        } else {
            held[index] += x;
            held_active[index] = 1;
        }
    };
    for (int k = 0; k < 4; ++k) if (selected[k]) accumulate(outputs[k], ct[k]);
    for (std::size_t k = part.list.size(); k-- > 0;) {
        const std::size_t i = part.list[k];
        if (tape.active[i]) pull(code, i, tape.seeds[i], inputs, p_bar, cx, types, v, accumulate);
    }
}

void Program::adjoint_held(const Variant& part, const Int* inputs, Cx* p_bar, bool cx, const Cx* v,
                           Cx* held, unsigned char* held_active) const {
    const auto& types = complex[cx];
    auto accumulate = [&](Int index, Cx x) {
        if (code[index].op != literal) {
            held[index] += x;
            held_active[index] = 1;
        }
    };
    for (std::size_t i = code.size(); i-- > 0;)
        if (!part.moves[i] && held_active[i]) pull(code, i, held[i], inputs, p_bar, cx, types, v, accumulate);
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

void Entries::hoist(const std::vector<Program>& programs, const std::vector<Int>& changing) {
    if (width > 32) return;
    std::map<std::pair<Int, std::uint32_t>, Int> known;
    tape_offset.assign(evaluations.size(), -1);
    variant.assign(evaluations.size(), -1);
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        if (!evaluations[i].swept) continue;
        std::uint32_t mask = 0;
        for (Int slot = 0; slot < width; ++slot)
            if (std::find(changing.begin(), changing.end(), inputs[i * width + slot]) != changing.end())
                mask |= 1u << slot;
        const Int program = evaluations[i].program;
        auto [where, added] = known.try_emplace({program, mask}, static_cast<Int>(variants.size()));
        if (added) variants.push_back(programs[program].variant(mask));
        variant[i] = where->second;
        tape_offset[i] = static_cast<Int>(tape_size);
        tape_size += programs[program].code.size();
    }
}

void Entries::fill_tapes(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& hoisted,
                         bool for_adjoint) const {
    hoisted.values.resize(tape_size);
    if (for_adjoint) {
        hoisted.held.assign(tape_size, {});
        hoisted.held_active.assign(tape_size, 0);
    }
    for (std::size_t i = 0; i < variant.size(); ++i)
        if (variant[i] >= 0)
            programs[evaluations[i].program].evaluate(inputs.data() + i * width, p, cx,
                                                      hoisted.values.data() + tape_offset[i]);
}

void Entries::evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                       Vec& values, Tape& tape, const Vec* constant, bool only_constant,
                       Hoisted* hoisted) const {
    const bool parts = hoisted && constant && !variant.empty();
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if (only_constant && swept) continue;
        const auto& fn = programs[program];
        const Int* args = inputs.data() + i * width;
        const Cx* v = nullptr;
        if (swept && parts) {
            Cx* row = hoisted->values.data() + tape_offset[i];
            fn.evaluate(variants[variant[i]], args, p, cx, row);
            v = row;
        } else if (swept || !constant) {
            fn.evaluate(args, p, cx, tape);
            v = tape.values.data();
        }
        for (Int k = first; k < first + count; ++k) {
            const auto [slot, output] = bindings[k];
            values[slot] = !swept && constant ? (*constant)[slot] : v[fn.outputs[output]];
        }
    }
}

void Entries::adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                      const Vec& ct, Cx* p_bar, Tape& tape,
                      EntrySubset subset, Hoisted* hoisted) const {
    const bool parts = hoisted && subset == swept_entries && !variant.empty();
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
        if (parts) {
            const auto& part = variants[variant[i]];
            Cx* row = hoisted->values.data() + tape_offset[i];
            fn.evaluate(part, args, p, cx, row);
            fn.adjoint(part, args, seeds, selected, p_bar, cx, row, tape,
                       hoisted->held.data() + tape_offset[i], hoisted->held_active.data() + tape_offset[i]);
        } else {
            fn.evaluate(args, p, cx, tape);
            fn.adjoint(args, seeds, selected, p_bar, cx, tape);
        }
    }
}

void Entries::adjoint_held(const std::vector<Program>& programs, bool cx, Cx* p_bar, Hoisted& hoisted) const {
    for (std::size_t i = 0; i < variant.size(); ++i)
        if (variant[i] >= 0)
            programs[evaluations[i].program].adjoint_held(
                variants[variant[i]], inputs.data() + i * width, p_bar, cx,
                hoisted.values.data() + tape_offset[i], hoisted.held.data() + tape_offset[i],
                hoisted.held_active.data() + tape_offset[i]);
}
}

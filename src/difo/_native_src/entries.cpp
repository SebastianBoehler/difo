#include "entries.h"
#include "entry_ops.h"

#include <algorithm>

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
                if (group.stride > 1) {
                    const Int n = group.stride;
                    auto* v = h.values.data() + tape_offset[group.rows.front()];
                    if (op == mul && fn.complex[cx][i]) {
                        for (Int j = 0; j < n; ++j)
                            v[i * n + j] = product(v[ins.left * n + j], v[ins.right * n + j]);
                    } else {
                        for (Int j = 0; j < n; ++j)
                            step(ins, i, inputs.data() + group.rows[j] * width, p, fn.complex[cx], TapeRow<Cx>{v + j, n});
                    }
                } else {
                    for (Int row : group.rows)
                        step(ins, i, inputs.data() + row * width, p, fn.complex[cx], h.values.data() + tape_offset[row]);
                }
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
            if (group.stride > 1) {
                const Int n = group.stride, base = tape_offset[group.rows.front()];
                auto* held = h.held.data() + base;
                auto* v = h.values.data() + base;
                if (!pull_products(ins, i, part, n, held, v)) {
                    dispatch(ins.op, [&](Int op) {
                        for (Int j = 0; j < n; ++j) {
                            auto accumulate = [&](Int k, Cx x) {
                                if (part.differentiable[k]) held[k * n + j] += x;
                            };
                            pull(op, fn.code, i, held[i * n + j], inputs.data() + group.rows[j] * width,
                                 p_bar, cx, fn.complex[cx], TapeRow<const Cx>{v + j, n}, accumulate);
                        }
                    });
                }
                std::fill_n(held + i * n, n, Cx{});
                continue;
            }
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
                           Cx* held, Int stride) const {
    auto accumulate = [&](Int index, Cx x) {
        if (part.differentiable[index]) held[index * stride] += x;
    };
    for (Int i : part.fixed_reverse)
        pull(code[i].op, code, i, held[i * stride], inputs, p_bar, cx, complex[cx],
             TapeRow<const Cx>{v, stride}, accumulate);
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
        if (variant[i] >= 0) {
            const auto& fn = programs[evaluations[i].program];
            auto* values = hoisted.values.data() + tape_offset[i];
            const Int stride = groups[variant[i]].stride;
            if (stride == 1) fn.evaluate(inputs.data() + i * width, p, cx, values);
            else for (std::size_t k = 0; k < fn.code.size(); ++k)
                step(fn.code[k], k, inputs.data() + i * width, p, fn.complex[cx], TapeRow<Cx>{values, stride});
        }
}

void Entries::evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                       Vec& values, Tape& tape, const Vec* constant, bool only_constant,
                       Hoisted* hoisted) const {
    const bool parts = hoisted && constant && !groups.empty();
    if (parts) {
        evaluate_groups(programs, p, cx, *hoisted);
        if (!column_outputs.empty()) {
            for (auto [slot, source] : column_outputs) values[slot] = hoisted->values[source];
            return;
        }
    }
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
    if (parts && !column_seeds.empty()) {
        Int j = 0;
        for (auto [destination, end] : column_seeds) {
            Cx total{};
            for (; j < end; ++j) total += ct[seed_slots[j]];
            hoisted->held[destination] += total;
        }
        reverse_groups(programs, cx, *hoisted, p_bar);
        return;
    }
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
                hoisted.values.data() + tape_offset[i], hoisted.held.data() + tape_offset[i], groups[variant[i]].stride);
}
}

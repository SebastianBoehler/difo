#include "entries.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace difo {
Variant Program::variant(std::uint32_t input_mask, unsigned outputs_used) const {
    Variant part;
    std::vector<unsigned char> moves(code.size());
    part.differentiable.assign(code.size(), 0);
    for (std::size_t i = 0; i < code.size(); ++i) {
        const auto& ins = code[i];
        // A sweep replaces its input slots. Only paths to other inputs need derivatives.
        if (ins.op == input) {
            moves[i] = ins.left < 32 && ((input_mask >> ins.left) & 1u);
            part.differentiable[i] = !moves[i];
        } else if (ins.op != literal) {
            auto depends = [&](const auto& flags) {
                return flags[ins.left] || (ins.right >= 0 && flags[ins.right]);
            };
            moves[i] = depends(moves);
            part.differentiable[i] = depends(part.differentiable);
        }

    }
    // Evaluate only the moving ancestors of bound outputs.
    std::vector<unsigned char> live(code.size());
    for (unsigned k = 0; k < outputs.size(); ++k)
        if (outputs_used & (1u << k)) live[outputs[k]] = 1;
    for (std::size_t i = code.size(); i-- > 0;) {
        if (!live[i] || !moves[i]) continue;
        part.forward.push_back(static_cast<Int>(i));
        if (code[i].op == input) continue;
        live[code[i].left] = 1;
        if (code[i].right >= 0) live[code[i].right] = 1;
    }
    std::reverse(part.forward.begin(), part.forward.end());
    // A bound output is active even when its numerical seed is zero.
    // Keep the original reverse order within both parts of the sweep.
    std::vector<unsigned char> active(code.size());
    for (unsigned k = 0; k < outputs.size(); ++k)
        if (outputs_used & (1u << k)) active[outputs[k]] = 1;
    for (std::size_t i = code.size(); i-- > 0;) {
        if (!active[i] || !part.differentiable[i]) continue;
        (moves[i] ? part.reverse : part.fixed_reverse).push_back(static_cast<Int>(i));
        if (code[i].op == input) continue;
        active[code[i].left] = 1;
        if (code[i].right >= 0) active[code[i].right] = 1;
    }
    return part;
}

void Entries::hoist(const std::vector<Program>& programs, const std::vector<Int>& changing) {
    for (auto row : evaluations)
        if (!row.swept)
            for (Int j = row.first; j < row.first + row.count; ++j)
                constant_slots.push_back(bindings[j].slot);
    if (width > 32) return;
    std::map<std::tuple<Int, std::uint32_t, unsigned>, Int> known;
    tape_offset.assign(evaluations.size(), -1);
    variant.assign(evaluations.size(), -1);
    for (std::size_t i = 0; i < evaluations.size(); ++i) {
        const auto [program, first, count, swept] = evaluations[i];
        if (!swept) continue;
        std::uint32_t mask = 0;
        for (Int slot = 0; slot < width; ++slot)
            if (std::find(changing.begin(), changing.end(), inputs[i * width + slot]) != changing.end())
                mask |= 1u << slot;
        unsigned used = 0;
        for (Int j = first; j < first + count; ++j) used |= 1u << bindings[j].output;
        auto [where, added] = known.try_emplace({program, mask, used}, static_cast<Int>(groups.size()));
        if (added) groups.push_back({program, programs[program].variant(mask, used), {}});
        groups[where->second].rows.push_back(static_cast<Int>(i));
        variant[i] = where->second;
        tape_offset[i] = static_cast<Int>(tape_size);
        tape_size += programs[program].code.size();
    }
}

// Place the same instruction of each component next to its peers. Only the
// Metal sweep requests this layout, before recording any tape addresses.
void Entries::arrange_columns(const std::vector<Program>& programs) {
    Int base = 0;
    for (auto& group : groups) {
        group.stride = static_cast<Int>(group.rows.size());
        for (Int j = 0; j < group.stride; ++j) tape_offset[group.rows[j]] = base + j;
        base += group.stride * static_cast<Int>(programs[group.program].code.size());
    }

    // Resolve each swept output address once for all frequencies. Coalesce
    // bindings of each output before adding to its held derivative.
    // Preserve both the original order of additions and shared output indices.
    for (std::size_t row = 0; row < variant.size(); ++row) {
        if (variant[row] < 0) continue;
        const auto& group = groups[variant[row]];
        const auto& eval = evaluations[row];
        for (Int j = eval.first; j < eval.first + eval.count; ++j) {
            const auto [slot, k] = bindings[j];
            const Int index = programs[eval.program].outputs[k];
            column_outputs.push_back({slot, tape_offset[row] + index * group.stride});
        }
        for (Int output = 0; output < 4; ++output) {
            const Int index = programs[eval.program].outputs[output];
            if (index < 0 || static_cast<std::size_t>(index) >= group.part.differentiable.size() ||
                !group.part.differentiable[index]) continue;
            const auto start = seed_slots.size();
            for (Int j = eval.first; j < eval.first + eval.count; ++j)
                if (bindings[j].output == output) seed_slots.push_back(bindings[j].slot);
            if (seed_slots.size() != start)
                column_seeds.push_back({tape_offset[row] + index * group.stride, static_cast<Int>(seed_slots.size())});
        }
    }
}
}

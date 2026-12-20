#include "solver.h"

namespace difo {
// Keep only frequency-dependent values read by pull() in entry_ops.h.
// Fixed operands stay on the per-design tape. Each component has its own
// offset, but components in the same group execute the same instructions.
std::vector<Int> MetalSweep::reverse_inputs(const Entries& entries, const std::vector<Program>& programs) {
    std::vector<Int> slots;
    for (const auto& group : entries.groups) {
        const auto& code = programs[group.program].code;
        const auto& part = group.part;
        std::vector<bool> live(code.size());
        for (Int i : part.reverse) {
            const auto& ins = code[i];
            const Int l = ins.left, r = ins.right;
            switch (ins.op) {
            case add:
            case sub:
            case neg:
            case conjugate:
                break;
            case mul:
                if (part.differentiable[l]) live[r] = true;
                if (part.differentiable[r]) live[l] = true;
                break;
            case div:
                live[r] = true;
                if (part.differentiable[r]) live[i] = true;
                break;
            case exp:
            case sqrt:
                live[i] = true;
                break;
            case square:
            case cosine:
            case sine:
            case cosh:
            case sinh:
            case projection:
                live[l] = true;
                break;
            default:
                throw std::invalid_argument("Unsupported swept derivative in Metal plan");
            }
        }
        for (Int row : group.rows)
            for (Int i : part.forward)
                if (live[i]) slots.push_back(entries.tape_offset[row] + i * group.stride);
    }
    std::sort(slots.begin(), slots.end());
    return slots;
}
} // namespace difo

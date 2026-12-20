#pragma once
#include "abi.h"

#include <array>

namespace difo {
struct Tape {
    Vec values, seeds;
    std::vector<unsigned char> active;
};

// Forward instructions for each sweep row and reverse instructions for the
// bound outputs. Fixed operands only need one reverse pass per design.
struct Variant {
    std::vector<Int> forward, reverse, fixed_reverse;
    std::vector<unsigned char> differentiable;
};

struct Program {
    std::vector<Instruction> code;
    std::array<Int, 4> outputs;
    std::array<std::vector<unsigned char>, 2> complex;

    explicit Program(const ProgramSpec& spec);
    void evaluate(const Int* inputs, const Cx* p, bool cx, Tape& tape) const;
    void adjoint(const Int* inputs, const std::array<Cx, 4>& ct,
                 const std::array<bool, 4>& selected, Cx* p_bar, bool cx, Tape& tape) const;

    Variant variant(std::uint32_t input_mask, unsigned outputs_used) const;
    // Write all instruction values for one evaluation.
    void evaluate(const Int* inputs, const Cx* p, bool cx, Cx* v) const;
    void adjoint_held(const Variant& part, const Int* inputs, Cx* p_bar, bool cx, const Cx* v,
                      Cx* held, Int stride) const;
};

enum EntrySubset { all_entries, constant_entries, swept_entries, streamed_entries };

struct Entries {
    struct Evaluation { Int program, first, count; bool swept; };
    struct Binding { Int slot, output; };
    std::vector<Evaluation> evaluations;
    std::vector<Binding> bindings;
    std::vector<Int> inputs;
    Int width;

    // Hoisting (set by hoist): a swept evaluation keeps its values in a buffer of `tape_size`
    // values at `tape_offset`. Per sweep row only its `variant` is evaluated and differentiated;
    // the sweep-independent instructions are evaluated by fill_tapes and differentiated by
    // adjoint_held, once per design.
    struct Hoisted {
        Vec values, held;
        void reset_adjoint() { held.assign(values.size(), {}); }
    };
    std::vector<Int> tape_offset, variant, constant_slots;
    struct Group {
        Int program;
        Variant part;
        std::vector<Int> rows;
        Int stride = 1;  // Distance between instructions of one component in the tape.
    };
    struct Seed { Int destination, end; };
    struct Output { Int slot, source; };
    std::vector<Output> column_outputs;
    std::vector<Seed> column_seeds;
    std::vector<Int> seed_slots;
    void arrange_columns(const std::vector<Program>& programs);
    std::vector<Group> groups;
    void reverse_groups(const std::vector<Program>& programs, bool cx, Hoisted& hoisted, Cx* p_bar) const;
    void evaluate_groups(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& hoisted) const;
    std::size_t tape_size = 0;

    explicit Entries(const EntrySpec& spec);
    void hoist(const std::vector<Program>& programs, const std::vector<Int>& changing);
    void fill_tapes(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& hoisted) const;
    void evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                  Vec& values, Tape& tape, const Vec* constant = nullptr, bool only_constant = false,
                  Hoisted* hoisted = nullptr) const;
    void adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                 const Vec& ct, Cx* p_bar, Tape& tape,
                 EntrySubset subset = all_entries, Hoisted* hoisted = nullptr) const;
    void adjoint_held(const std::vector<Program>& programs, bool cx, Cx* p_bar, Hoisted& hoisted) const;
};
}

#pragma once
#include "abi.h"

#include <array>

namespace difo {
struct Tape {
    Vec values, seeds;
    std::vector<unsigned char> active;
};

// The instructions of a program that depend on a set of its input slots (`list`, in order;
// `moves` flags them), for evaluations whose other inputs stay fixed over a sweep.
struct Variant {
    std::vector<Int> list;
    std::vector<unsigned char> moves;
};

struct Program {
    std::vector<Instruction> code;
    std::array<Int, 4> outputs;
    std::array<std::vector<unsigned char>, 2> complex;

    explicit Program(const ProgramSpec& spec);
    void evaluate(const Int* inputs, const Cx* p, bool cx, Tape& tape) const;
    void adjoint(const Int* inputs, const std::array<Cx, 4>& ct,
                 const std::array<bool, 4>& selected, Cx* p_bar, bool cx, Tape& tape) const;

    Variant variant(std::uint32_t input_mask) const;
    // On the values v[0..code.size()) of one evaluation: all instructions, or those of a variant.
    void evaluate(const Int* inputs, const Cx* p, bool cx, Cx* v) const;
    void evaluate(const Variant& part, const Int* inputs, const Cx* p, bool cx, Cx* v) const;
    // Reverse pass of the variant's instructions. A seed that reaches another instruction is
    // added to `held` (flagged in `held_active`); adjoint_held propagates those, once.
    void adjoint(const Variant& part, const Int* inputs, const std::array<Cx, 4>& ct,
                 const std::array<bool, 4>& selected, Cx* p_bar, bool cx, const Cx* v, Tape& tape,
                 Cx* held, unsigned char* held_active) const;
    void adjoint_held(const Variant& part, const Int* inputs, Cx* p_bar, bool cx, const Cx* v,
                      Cx* held, unsigned char* held_active) const;
};

enum EntrySubset { all_entries, constant_entries, swept_entries };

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
        std::vector<unsigned char> held_active;
    };
    std::vector<Int> tape_offset, variant;
    std::vector<Variant> variants;
    std::size_t tape_size = 0;

    explicit Entries(const EntrySpec& spec);
    void hoist(const std::vector<Program>& programs, const std::vector<Int>& changing);
    void fill_tapes(const std::vector<Program>& programs, const Cx* p, bool cx, Hoisted& hoisted,
                    bool for_adjoint = false) const;
    void evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                  Vec& values, Tape& tape, const Vec* constant = nullptr, bool only_constant = false,
                  Hoisted* hoisted = nullptr) const;
    void adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                 const Vec& ct, Cx* p_bar, Tape& tape,
                 EntrySubset subset = all_entries, Hoisted* hoisted = nullptr) const;
    void adjoint_held(const std::vector<Program>& programs, bool cx, Cx* p_bar, Hoisted& hoisted) const;
};
}

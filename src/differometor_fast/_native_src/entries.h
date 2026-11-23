#pragma once
#include "abi.h"

#include <array>

namespace dff {
struct Tape {
    Vec values, seeds;
    std::vector<unsigned char> active;
};

struct Program {
    std::vector<Instruction> code;
    std::array<Int, 4> outputs;
    std::array<std::vector<unsigned char>, 2> complex;

    explicit Program(const ProgramSpec& spec);
    void evaluate(const Int* inputs, const Cx* p, bool cx, Tape& tape) const;
    void adjoint(const Int* inputs, const std::array<Cx, 4>& ct,
                 const std::array<bool, 4>& selected, Cx* p_bar, bool cx, Tape& tape) const;
};

enum EntrySubset { all_entries, constant_entries, swept_entries };

struct Entries {
    struct Evaluation { Int program, first, count; bool swept; };
    struct Binding { Int slot, output; };
    std::vector<Evaluation> evaluations;
    std::vector<Binding> bindings;
    std::vector<Int> inputs;
    Int width;

    explicit Entries(const EntrySpec& spec);
    void evaluate(const std::vector<Program>& programs, const Cx* p, bool cx,
                  Vec& values, Tape& tape, const Vec* constant = nullptr, bool only_constant = false) const;
    void adjoint(const std::vector<Program>& programs, const Cx* p, bool cx,
                 const Vec& ct, Cx* p_bar, Tape& tape,
                 EntrySubset subset = all_entries) const;
};
}

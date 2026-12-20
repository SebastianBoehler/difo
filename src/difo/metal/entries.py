"""Turn swept native component programs into grouped Metal loops over matching entries."""

from collections import defaultdict

import numpy as np

from difo import _native_programs as op


def _expression(kind, x, y):
    if kind == op._ADD:
        return f"{x}+{y}"
    if kind == op._SUB:
        return f"{x}-{y}"
    if kind == op._MUL:
        return f"mul({x},{y})"
    if kind == op._NEG:
        return f"-{x}"
    if kind == op._SQUARE:
        return f"mul({x},{x})"
    if kind == op._DIV:
        return f"mul({x},inv({y}))"
    if kind == op._CONJ:
        return f"cj({x})"
    if kind == op._EXP:
        return f"exp({x}.x)*float2(cos({x}.y),sin({x}.y))"
    if kind == op._SIN:
        return f"float2(sin({x}.x)*cosh({x}.y),cos({x}.x)*sinh({x}.y))"
    raise ValueError(f"Unsupported frequency-dependent opcode {kind}")


def _program(code, moving, rows):
    names = []
    swept = set()
    lines = []
    for i, (kind, left, right, _, _) in enumerate(code):
        name = f"t[{i}]"
        if kind == op._INPUT:
            if moving[left] >= 0:
                swept.add(i)
                name = f"float2(freq[{moving[left]}*{rows}+row],0)"
        elif kind != op._LITERAL:
            x = names[left]
            y = names[right] if right >= 0 else None
            if left in swept or right in swept:
                swept.add(i)
                name = f"e{i}"
                lines.append(f"float2 {name}={_expression(kind, x, y)};")
        names.append(name)
    return lines, names


def entries(plan, offset):
    if np.iscomplexobj(plan.scv) and np.any(plan.scv.imag):
        raise ValueError("Metal screening expects real frequencies")
    programs = list(plan.programs.values())
    evaluations, inputs, bindings, width = plan.sig
    if width > 32:
        raise ValueError("Metal requires native entry hoisting")
    frequencies = {int(k): i for i, k in enumerate(plan.sci)}
    groups = defaultdict(list)
    size = 0
    for (program, first, count, swept), args in zip(evaluations, inputs, strict=True):
        if not swept:
            continue
        moving = tuple(frequencies.get(int(k), -1) for k in args)
        slots, outputs = bindings[first : first + count].T
        groups[program, moving, tuple(outputs)].append((size, *slots))
        size += len(programs[program][1])
    stride = offset + len(plan.spos) + size
    body = []
    tables = []
    for g, ((program, moving, outputs), items) in enumerate(groups.items()):
        _, code, indices = programs[program]
        lines, names = _program(code, moving, plan.ns_rows)
        values = ",".join(str(int(v)) for item in items for v in item)
        tables.append(f"constant uint group{g}[]={{{values}}};")
        body += [
            "#pragma clang loop unroll(disable)",
            f"for(uint i=0;i<{len(items)};i++){{",
            f"auto a=group{g}+i*{len(outputs) + 1}; auto t=tape+a[0];",
            *lines,
        ]
        for j, output in enumerate(outputs):
            body.append(f"v[a[{j + 1}]*{plan.ns_rows}]={names[indices[output]]};")
        body.append("}")
    freq = ",".join(f"{float(x):.12e}f" for x in plan.scv.real.T.flat)
    body = "\n".join(body)
    tables = "\n".join(tables)
    return (
        stride,
        f"""
constant float freq[]={{{freq}}};
{tables}
kernel void assemble(const device float2* inputs [[buffer(0)]], device float2* matrix [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {{
    uint row=id%{plan.ns_rows}u;
    auto d=inputs+(id/{plan.ns_rows}u)*{stride}u;
    auto tape=d+{offset + len(plan.spos)};
    auto v=matrix+(id/{plan.ns_rows}u)*{len(plan.spos) * plan.ns_rows}u+row;
{body}
}}
""",
    )

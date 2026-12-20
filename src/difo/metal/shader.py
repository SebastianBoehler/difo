"""Specialize the sparse signal solve to one UIFO topology and its measured ports."""

import numpy as np

from difo._sparselu import min_degree_order

from .entries import entries

HEADER = """
#include <metal_stdlib>
using namespace metal;
inline float2 cj(float2 a) { return float2(a.x,-a.y); }
inline float2 mul(float2 a,float2 b) { return fma(a.xx,b,a.yy*float2(-b.y,b.x)); }
inline float2 inv(float2 a) {
    float scale = max(abs(a.x),abs(a.y));
    float2 b=a/scale;
    return cj(b)/dot(b,b)/scale;
}
"""
SOLVE = """
kernel void screen(const device float2* inputs [[buffer(0)]], device float2* out [[buffer(1)]],
                   const device float2* matrix [[buffer(2)]], uint id [[thread_position_in_grid]]) {
"""


def shader(plan, detectors, quantum):
    n, rows = plan.ns, plan.ns_rows
    offset = plan.nc + (n + len(plan.npos) if quantum else 0)
    stride, assembly = entries(plan, offset)
    code = [
        HEADER,
        assembly,
        SOLVE,
        f"auto d=inputs+(id/{rows}u)*{stride}u; auto v=matrix+(id/{rows}u)*{len(plan.spos) * rows}u+id%{rows}u;",
    ]
    placements = dict(plan.placements)
    moving = {int(k) for _, first, count, swept in plan.sig[0] if swept for k in plan.sig[2][first : first + count, 0]}

    def emit(expr):
        name = f"t{len(code)}"
        code.append(f"float2 {name}={expr};")
        return name

    def product(a, b):
        if a == "one":
            return b
        if b == "one":
            return a
        return f"mul({a},{b})"

    def update(row, j, a, b):
        term = product(a, b)
        row[j] = emit(f"{row[j]}-{term}" if j in row else f"-{term}")

    # Eliminate S x = b. Apply the same row operations to the signal RHS.
    # The noise solve uses the transposed factors in reverse order.
    mat = [dict() for _ in range(n)]
    pattern = np.zeros((n, n), bool)
    dynamic = set(plan.sig[2][:, 0]) | set(plan.placements[:, 0])
    for k, pos in enumerate(plan.spos):
        i, j = divmod(int(pos), n + 1)
        if j != n:
            pattern[i, j] = True
        value = f"v[{k * rows}]" if k in moving else f"d[{offset + k}]"
        if k in placements:
            value = f"mul({value},-d[{placements[k]}])"
        if (plan.nc <= i < 2 * plan.nc and j >= plan.nc) or (i >= 2 * plan.nc and j < plan.nc):
            value = f"cj({value})"
        mat[i][j] = "one" if k not in dynamic and plan.sbase[k] == 1 else value
    code.append("float2 one=float2(1,0);")
    weights = {int(i): f"cj(d[{plan.nc + i}])" for i in np.flatnonzero(plan.selectors)} if quantum else {}
    factors = []
    for k in min_degree_order(pattern).tolist():
        row = mat[k]
        mat[k] = {}
        pivot = row.pop(k)
        diag = "one" if pivot == "one" else emit(f"inv({pivot})")
        lower = {}
        for i, other in enumerate(mat):
            if k not in other:
                continue
            l = other.pop(k)
            lower[i] = l if diag == "one" else emit(product(l, diag))
            for j, u in row.items():
                update(other, j, lower[i], u)
        if k in weights:
            weights[k] = emit(product(weights[k], diag))
            for j, u in row.items():
                if j != n:
                    update(weights, j, weights[k], u)
        factors.append((k, row, diag, lower))

    x = {}
    for k, row, diag, lower in reversed(factors):
        if n in row:
            x[k] = row.pop(n)
        for j, u in row.items():
            if j in x:
                update(x, k, u, x[j])
        if k in x and diag != "one":
            x[k] = emit(product(x[k], diag))
        if quantum:
            for i, l in lower.items():
                if i in weights:
                    update(weights, k, l, weights[i])

    def port(i):
        return f"(mul(cj(d[{i}]),{x[i]})+mul(d[{i}],{x[i + plan.nc]}))"

    code.append(f"float signal=length({'-'.join(port(int(i)) for i in detectors)});")
    code.append("float power=0;")
    if quantum:
        for slot, pos in enumerate(plan.npos):
            i, j = divmod(int(pos), n)
            if i in weights and j in weights:
                code.append(f"power+=dot(cj({weights[i]}),mul(d[{plan.nc + n + slot}],cj({weights[j]})));")
    code.append("out[id]=float2(signal,power); }")
    return "\n".join(code)

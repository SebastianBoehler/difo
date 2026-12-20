#include <metal_stdlib>
using namespace metal;

// A complex number is (real_hi, imag_hi, real_lo, imag_lo).
// Safe math preserves the rounding errors in TwoSum and TwoProd.
inline float4 renorm(float2 a, float2 b) {
    float2 s = a + b;
    return float4(s, b - (s - a));
}

inline float4 sub(float4 a, float4 b) {
    float2 s = a.xy - b.xy;
    float2 t = s - a.xy;
    float2 err = (a.xy - (s - t)) - (b.xy + t);
    return renorm(s, err + (a.zw - b.zw));
}

inline float4 prod(float2 a, float2 b, float2 al, float2 bl) {
    float2 p = a * b;
    return float4(p, fma(a, b, -p) + fma(al, b, a * bl));
}

inline float4 mul(float4 a, float4 b) {
    return sub(prod(a.xx, b.xy, a.zz, b.zw),
               prod(a.yy, float2(b.y, -b.x), a.ww, float2(b.w, -b.z)));
}

inline float4 inverse(float4 a) {
    float scale = max(abs(a.x), abs(a.y));
    float2 b = a.xy / scale;
    float4 r = float4(float2(b.x,-b.y) / dot(b,b) / scale, 0, 0);
    return sub(r, mul(r,sub(mul(a,r),float4(1,0,0,0))));
}

struct Shape { uint n, count, slots, direct, transposed, end, mode; };

// A separate factor kernel needs no per-group scratch or RHS buffers.
kernel void factor(device float4* lu [[buffer(0)]], const device ushort4* plan [[buffer(2)]],
                   constant Shape& s [[buffer(3)]], uint lane [[thread_index_in_threadgroup]],
                   uint width [[threads_per_simdgroup]], uint id [[threadgroup_position_in_grid]]) {
    lu += id*s.slots;
    for (uint k = 0; k < s.direct;) {
        uint end = k + 1 + plan[k].x;
        for (uint index = k+1+lane; index < end; index += width) {
            ushort4 op = plan[index];
            if (op.w == 0) lu[op.x] = sub(lu[op.x], mul(lu[op.y],lu[op.z]));
            else if (op.w == 1) lu[op.x] = inverse(lu[op.x]);
            else lu[op.x] = mul(lu[op.x],lu[op.y]);
        }
        simdgroup_barrier(mem_flags::mem_device);
        k = end;
    }
}

// One SIMD group owns each vector. Working in place avoids reserving a full
// complex solution in threadgroup memory for each resident group.
kernel void solve(const device float4* lu [[buffer(0)]], device float4* x [[buffer(1)]],
                  const device ushort4* plan [[buffer(2)]], constant Shape& s [[buffer(3)]],
                  const device uchar* done [[buffer(4)]],
                  uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_simdgroup]],
                  uint id [[threadgroup_position_in_grid]]) {
    lu += (id % s.count)*s.slots;
    if (done[id]) return;
    x += id*s.n;
    bool tr = id >= s.count || s.mode == 2;
    uint begin = tr ? s.transposed : s.direct;
    uint end = tr ? s.end : s.transposed;
    for (uint k = begin; k < end;) {
        uint next = k + 1 + plan[k].x;
        for (uint index = k+1+lane; index < next; index += width) {
            ushort4 op = plan[index];
            float4 v = mul(lu[op.y],x[op.z]);
            x[op.x] = op.w == 3 ? sub(x[op.x], v) : v;
        }
        simdgroup_barrier(mem_flags::mem_device);
        k = next;
    }
}

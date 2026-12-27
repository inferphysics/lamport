// FP16 storage, FP32 arithmetic. All grids match the fixed shapes in plan.py.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void populate(__global uint4 *buf, uint key) {
    uint i = get_global_id(0);
    uint4 address = 4u*i + (uint4)(0u, 1u, 2u, 3u);
    buf[i] = (address ^ key) * 0x85ebca6bu + 0xc2b2ae35u;
}

// Return every stripe's sum so the host can verify the read, including wraparound.
__kernel void stream(__global const uint4 *buf, __global uint *sums) {
    size_t tid = get_global_id(0);
    uint4 acc = (uint4)(0);
    for (size_t i = 0; i < 16; ++i)
        acc += buf[tid + i*get_global_size(0)];
    sums[tid] = acc.s0 + acc.s1 + acc.s2 + acc.s3;
}

// Four independent queries reuse a tile of weights. Split K eight ways to
// keep work in flight even for the 1024-column output projection.
__kernel void decode(__global const half *x, __global const half *w,
                     __global float *y, int k, int n) {
    int c = get_global_id(0);
    int lane = get_local_id(1);
    int id = 32*lane + get_local_id(0);
    float4 part[4] = {(float4)(0), (float4)(0), (float4)(0), (float4)(0)};
    for (int j = lane; j < k; j += 8) {
        float4 row = vload_half4(j*(n/4) + c, w);
        for (int a = 0; a < 4; ++a)
            part[a] = fma((float4)(vload_half(a*k + j, x)), row, part[a]);
    }
    __local float4 partial[4][256];
    for (int a = 0; a < 4; ++a)
        partial[a][id] = part[a];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        for (int a = 0; a < 4; ++a) {
            float4 v = partial[a][id];
            for (int i = 1; i < 8; ++i)
                v += partial[a][32*i + id];
            vstore4(v, a*(n/4) + c, y);
        }
    }
}

// A group computes a 16-row, 64-column output tile.
__kernel void project(__global const half *x, __global const half *w,
                      __global float *y, int k, int n) {
    int r = get_global_id(1), c = get_global_id(0);
    int u = get_local_id(0), v = get_local_id(1);
    __local float a[16][17];
    __local float4 b[16][16];
    float4 acc = (float4)(0);
    for (int j = 0; j < k; j += 16) {
        a[v][u] = vload_half(r*k + j + u, x);
        b[v][u] = vload_half4((j + v)*(n/4) + c, w);
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int t = 0; t < 16; ++t)
            acc = fma((float4)(a[v][t]), b[t][u], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    vstore4(acc, r*(n/4) + c, y);
}

// One group per query head. Pairs of queries see the same 128-wide K and V.
// Each lane owns one output component. All scores are visible, with no mask.
__kernel void gqa(__global const half *q, __global const half *k,
                  __global const half *v, __global float *out, int length,
                  __local float *score) {
    int h = get_group_id(0), d = get_local_id(0);
    int base = (h/2)*length;
    __local float scratch[128];
    __local float4 query[32];
    if (d < 32) query[d] = vload_half4(32*h + d, q);
    barrier(CLK_LOCAL_MEM_FENCE);
    float top = -INFINITY;
    for (int p = d; p < length; p += 128) {
        float4 dots = (float4)(0);
        for (int i = 0; i < 32; ++i)
            dots = fma(query[i], vload_half4((base + p)*32 + i, k), dots);
        float s = (dots.x + dots.y + dots.z + dots.w) * 0.08838834764831845f;
        score[p] = s;
        top = fmax(top, s);
    }
    scratch[d] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 64; step > 0; step /= 2) {
        if (d < step) scratch[d] = fmax(scratch[d], scratch[d + step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float peak = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    for (int p = d; p < length; p += 128) {
        float vexp = exp(score[p] - peak);
        score[p] = vexp;
        total += vexp;
    }
    scratch[d] = total;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 64; step > 0; step /= 2) {
        if (d < step) scratch[d] += scratch[d + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mix = 0.0f;
    for (int p = 0; p < length; ++p)
        mix = fma(score[p], vload_half((base + p)*128 + d, v), mix);
    out[h*128 + d] = mix / scratch[0];
}

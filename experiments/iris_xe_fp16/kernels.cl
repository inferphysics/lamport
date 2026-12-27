// Experimental FP16 resident kernels for one Iris Xe. Build with -cl-std=CL1.2.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Adjacent lanes visit adjacent vectors. The checksum is checked on the CPU.
__kernel void stream(__global const uint4 *input, __global uint4 *out, int vectors)
{
    int lane = get_global_id(0);
    uint4 sum = 0;
    for (int i = lane; i < vectors; i += get_global_size(0))
        sum += input[i];
    out[lane] = sum;
}

// One work item owns a 4x8 output tile. All shapes are multiples of the tile.
// A [heads, M, K], B [heads, K, N]. K is a multiple of eight.
__kernel void project(__global const half *a, __global const half *b,
                      __global half *out, int m, int k, int n)
{
    int x = get_global_id(0) * 8;
    int y = get_global_id(1) * 4;
    int h = get_global_id(2);
    a += (h * m + y) * k;
    b += h * k * n + x;
    out += (h * m + y) * n + x;
    half8 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int i = 0; i < k; i += 8) {
        half8 a0 = vload8(0, a + i);
        half8 a1 = vload8(0, a + k + i);
        half8 a2 = vload8(0, a + 2 * k + i);
        half8 a3 = vload8(0, a + 3 * k + i);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            half8 w = vload8(0, b + (i+j)*n);
            c0 = fma((half8)a0[j], w, c0);
            c1 = fma((half8)a1[j], w, c1);
            c2 = fma((half8)a2[j], w, c2);
            c3 = fma((half8)a3[j], w, c3);
        }
    }
    vstore8(c0, 0, out);
    vstore8(c1, 0, out + n);
    vstore8(c2, 0, out + 2*n);
    vstore8(c3, 0, out + 3*n);
}

// Unmasked attention. One group per query. FP32 softmax with FP16 storage.
__kernel void normalize_rows(__global half *scores, int keys, float scale)
{
    int lane = get_local_id(0);
    scores += get_group_id(0) * keys;
    __local float scratch[64];
    float top = -INFINITY;
    for (int j = lane; j < keys; j += 64)
        top = fmax(top, convert_float(scores[j]) * scale);
    scratch[lane] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 32; d > 0; d >>= 1) {
        if (lane < d) scratch[lane] = fmax(scratch[lane], scratch[lane+d]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    top = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0;
    for (int j = lane; j < keys; j += 64)
        sum += exp(convert_float(scores[j]) * scale - top);
    scratch[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 32; d > 0; d >>= 1) {
        if (lane < d) scratch[lane] += scratch[lane+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inverse = 1.0f / scratch[0];
    for (int j = lane; j < keys; j += 64)
        scores[j] = convert_half_rte(exp(convert_float(scores[j]) * scale - top) * inverse);
}

// Single-row holdout. The weights here are stored as [N, K].
__kernel void matvec(__global const half *a, __global const half *weights,
                     __global half *out, int k)
{
    int col = get_group_id(0);
    int lane = get_local_id(0);
    __local float sums[64];
    float8 product = 0;
    for (int i = lane * 8; i < k; i += 64 * 8) {
        float8 x = convert_float8(vload8(0, a + i));
        float8 w = convert_float8(vload8(0, weights + col * k + i));
        product = fma(x, w, product);
    }
    float4 tmp = product.hi + product.lo;
    sums[lane] = tmp.x + tmp.y + tmp.z + tmp.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 32; d > 0; d >>= 1) {
        if (lane < d) sums[lane] += sums[lane+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[col] = convert_half_rte(sums[0]);
}

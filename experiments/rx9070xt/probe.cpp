// probe.cpp — read-bandwidth probe for one AMD GPU (HIP).
// Allocates a 1 GiB buffer, writes it, then times 20 whole-buffer read passes.
// Prints one JSON object on stdout.
//
// Build: hipcc -O3 --offload-arch=gfx1201 probe.cpp -o probe
// Run:   ./probe [bytes] [reps]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP error %s at %s\n", hipGetErrorString(e), #x); exit(1); } } while (0)

__global__ void fill_kernel(float4* p, size_t n, float v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = make_float4(v, v, v, v);
}

__global__ void read_kernel(const float4* p, size_t n, float* out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n; i += stride) {
        float4 v = p[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    if (s == 1234567.f) out[0] = s;   // never taken; keeps the loads alive
}

int main(int argc, char** argv) {
    size_t bytes = argc > 1 ? strtoull(argv[1], nullptr, 10) : (1ull << 30);
    int reps = argc > 2 ? atoi(argv[2]) : 20;
    double seconds = argc > 3 ? atof(argv[3]) : 0.0;   // >0: keep reading for this long
    size_t n = bytes / sizeof(float4);

    int dev = 0;
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, dev));
    CK(hipSetDevice(dev));

    float4* buf = nullptr;
    float* out = nullptr;
    CK(hipMalloc(&buf, bytes));
    CK(hipMalloc(&out, sizeof(float)));
    fill_kernel<<<1024, 256>>>(buf, n, 1.f);
    CK(hipDeviceSynchronize());

    std::vector<float> ms;
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    int passes = 0;
    if (seconds > 0.0) {
        hipEvent_t t0, t1;
        CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
        CK(hipEventRecord(t0));
        do {
            read_kernel<<<1024, 256>>>(buf, n, out);
            passes++;
            CK(hipEventSynchronize(t0));
            CK(hipEventRecord(t1));
            CK(hipEventSynchronize(t1));
            float now = 0.f;
            CK(hipEventElapsedTime(&now, t0, t1));
            if (now >= seconds * 1000.f) break;
        } while (true);
        float t = 0.f;
        CK(hipEventElapsedTime(&t, t0, t1));
        ms.push_back(t);
    } else
    for (int r = 0; r < reps; r++) {
        CK(hipEventRecord(a));
        read_kernel<<<1024, 256>>>(buf, n, out);
        CK(hipEventRecord(b));
        CK(hipEventSynchronize(b));
        float t = 0.f;
        CK(hipEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(hipFree(buf)); CK(hipFree(out));

    printf("{\"device\": \"%s\", \"gcn\": \"%s\", \"bytes\": %zu, \"reps\": %d, \"passes\": %d, \"read_ms\": [",
           prop.name, prop.gcnArchName, bytes, reps, passes);
    for (size_t r = 0; r < ms.size(); r++) printf("%s%.4f", r ? ", " : "", ms[r]);
    printf("]}\n");
    return 0;
}

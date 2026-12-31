// Independent trust check for the 80-core M5 Ultra. See HARDWARE.md.
// Build with ARC. No external shader compiler or imported model required.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool good, const char *why) {
    if (!good) {
        std::fprintf(stderr, "%s\n", why);
        std::exit(1);
    }
}

// Four coalesced strips of 256 float4s per threadgroup, one answer per SIMD group.
static const char *shader = R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void partial_sum(device const float4 *src [[buffer(0)]],
                        device float *dst [[buffer(1)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint n [[simdgroups_per_threadgroup]]) {
    uint i = g * 1024 + t;
    float4 sum = (src[i] + src[i + 256]) + (src[i + 512] + src[i + 768]);
    float s = simd_sum((sum.x + sum.y) + (sum.z + sum.w));
    if (!lane) dst[g * n + simd] = s;
}
)metal";

static void run(int index) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require([dev.name isEqualToString:@"Apple M5 Ultra"] && dev.hasUnifiedMemory, "wrong GPU");
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError *error = nil;
    id<MTLLibrary> library = [dev newLibraryWithSource:@(shader) options:nil error:&error];
    require(library != nil, error ? error.localizedDescription.UTF8String : "shader");
    id<MTLComputePipelineState> pipeline =
        [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"partial_sum"]
                                          error:&error];
    require(queue && pipeline && pipeline.maxTotalThreadsPerThreadgroup >= 256, "pipeline");
    const size_t width = pipeline.threadExecutionWidth;
    require(width > 0 && 256 % width == 0, "SIMD width");
    const size_t parts = 256 / width;
    const unsigned seed = 9400 + index;
    std::mt19937 rng(seed);
    const int orders[][4] = {{128, 256, 512, 1024}, {1024, 512, 256, 128},
                             {512, 1024, 128, 256}, {256, 128, 1024, 512}};
    std::printf("{\"gpu\":\"Apple M5 Ultra\",\"width\":%zu,\"seed\":%u,\"runs\":[\n",
                width, seed);
    bool first = true;
    for (int mib : orders[index]) @autoreleasepool {
        const size_t bytes = size_t(mib) << 20;
        const size_t groups = bytes / (4096 * sizeof(float));
        const size_t destBytes = groups * parts * sizeof(float);
        id<MTLBuffer> src = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:destBytes options:MTLResourceStorageModeShared];
        require(src && dst, "shared buffers");
        auto in = static_cast<float *>(src.contents);
        auto out = static_cast<float *>(dst.contents);
        std::vector<unsigned> ref(groups, 0);
        unsigned long long total = 0;
        for (size_t g = 0; g < groups; ++g) {
            for (size_t i = 0; i < 4096; ++i) {
                const unsigned v = 1 + (rng() & 31);
                in[g * 4096 + i] = float(v);
                ref[g] += v;
            }
            total += ref[g];
        }
        std::printf("%s{\"mib\":%d,\"output_bytes\":%zu,\"sum\":%llu,\"ns\":[",
                    first ? "" : ",\n", mib, destBytes, total);
        first = false;
        for (int k = 0; k < 25; ++k) @autoreleasepool {
            std::fill_n(out, groups * parts, -1.0f);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            using namespace std::chrono;
            const auto start = steady_clock::now();
            [cmd commit];
            [cmd waitUntilCompleted];
            const auto elapsed = duration_cast<nanoseconds>(steady_clock::now() - start);
            require(cmd.status == MTLCommandBufferStatusCompleted, "command");
            const double begin = cmd.GPUStartTime, end = cmd.GPUEndTime;
            require(begin > 0 && end > begin && std::isfinite(end), "GPU clock");
            const long long gpu = std::llround((end - begin) * 1e9);
            // Every partial and total is a positive integer <= 4096*32 < 2^24.
            for (size_t g = 0; g < groups; ++g) {
                float sum = 0;
                for (size_t p = 0; p < parts; ++p) {
                    const float x = out[g * parts + p];
                    require(x > 0, "missing output");
                    sum += x;
                }
                require(sum == float(ref[g]), "mismatch");
            }
            std::printf("%s[%lld,%lld]", k ? "," : "", gpu, (long long)elapsed.count());
        }
        std::printf("]}");
    }
    std::puts("\n]}");
}

int main(int argc, char **argv) {
    require(argc == 2 && std::strlen(argv[1]) == 1 && argv[1][0] >= '0' &&
            argv[1][0] <= '3', "usage: read_check {0..3}");
    @autoreleasepool { run(argv[1][0] - '0'); }
}

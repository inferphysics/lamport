// Local Metal probe. Emit only aggregate hardware properties and numeric observations.
import Foundation
import Metal
import MetalPerformanceShaders

func stop(_ reason: String) -> Never {
    FileHandle.standardError.write(Data((reason + "\n").utf8))
    exit(1)
}

func coreCount() throws -> Int {
    let p = Process(), pipe = Pipe()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/system_profiler")
    p.arguments = ["-json", "SPDisplaysDataType"]
    p.standardOutput = pipe
    try p.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    struct GPU: Decodable { let sppci_cores: String, sppci_model: String }
    struct Report: Decodable { let SPDisplaysDataType: [GPU] }
    let devices = try JSONDecoder().decode(Report.self, from: data).SPDisplaysDataType
    guard devices.count == 1, devices[0].sppci_model == "Apple M5 Pro",
          let cores = Int(devices[0].sppci_cores) else { stop("Expected one M5 Pro") }
    return cores
}

let arg = CommandLine.arguments.dropFirst().first ?? ""
let smoke = arg == "smoke"
guard let run = Int(smoke ? "0" : arg), (0...2).contains(run) else { stop("Use smoke, 0, 1 or 2") }
guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue(),
      gpu.name == "Apple M5 Pro", gpu.hasUnifiedMemory, MPSSupportsMTLDevice(gpu)
else { stop("An M5 Pro with Metal and MPS is required") }
let host = ProcessInfo.processInfo
let cores = try coreCount(), devices = MTLCopyAllDevices().count
guard cores == 20, devices == 1 else { stop("Expected one 20-core GPU") }
let deadline = host.systemUptime + 30

// Seeded, non-constant input. All setup and CPU validation are outside GPU timestamps.
var seed = UInt64(982451653 + run)
func word() -> UInt32 {
    seed = seed &* 6364136223846793005 &+ 1442695040888963407
    return UInt32(seed >> 32)
}

func time(_ encode: (MTLCommandBuffer) -> Void) -> [Int] {
    (0..<(smoke ? 2 : 14)).map { _ in
        autoreleasepool {
            guard host.systemUptime < deadline, host.thermalState.rawValue < 2,
                  let cmd = queue.makeCommandBuffer() else { stop("Time or thermal limit") }
            encode(cmd)
            cmd.commit()
            cmd.waitUntilCompleted()
            guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime
            else { stop("Invalid command status or GPU timestamp") }
            return Int(((cmd.gpuEndTime - cmd.gpuStartTime) * 1e9).rounded())
        }
    }
}

let kernel = """
#include <metal_stdlib>
using namespace metal;
kernel void stream(device const uint4* src [[buffer(0)]],
                   device uint4* dst [[buffer(1)]],
                   constant uint& count [[buffer(2)]],
                   uint lane [[thread_position_in_grid]]) {
    uint4 value(0);
    for (uint i = lane; i < count; i += 65536) value ^= src[i];
    dst[lane] = value;
}
"""
let library = try gpu.makeLibrary(source: kernel, options: nil)
let pipeline = try gpu.makeComputePipelineState(function: library.makeFunction(name: "stream")!)

func stream(_ mib: Int) -> [String: Any] {
    let size = mib << 20, lanes = 65536
    let input = gpu.makeBuffer(length: size, options: .storageModeShared)!
    let output = gpu.makeBuffer(length: lanes * 16, options: .storageModeShared)!
    let p = input.contents().assumingMemoryBound(to: UInt32.self)
    var expected = [UInt32](repeating: 0, count: lanes * 4)
    for i in 0..<(size / 4) {
        let x = word()
        p[i] = x
        expected[i % expected.count] ^= x
    }
    var count = UInt32(size / 16)
    let ns = time { cmd in
        let e = cmd.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline)
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(output, offset: 0, index: 1)
        e.setBytes(&count, length: 4, index: 2)
        e.dispatchThreads(MTLSize(width: lanes, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding()
    }
    let out = output.contents().assumingMemoryBound(to: UInt32.self)
    guard expected.indices.allSatisfy({ expected[$0] == out[$0] }) else { stop("Read mismatch") }
    return ["case": "read-\(mib)", "ns": ns, "verified_words": expected.count]
}

func matrix(_ rows: Int, _ cols: Int, fill: Bool = false) -> MPSMatrix {
    let d = MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: cols * 2, dataType: .float16)
    let m = MPSMatrix(device: gpu, descriptor: d)
    if fill {
        let p = m.data.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<(rows * cols) {
            p[i] = Float16(Int(word() >> 24) - 128) / 1024
        }
    }
    return m
}

func projection(_ role: String, _ rows: Int, _ depth: Int, _ cols: Int) -> [String: Any] {
    let attn = role == "attention"
    let scale = attn ? 1 / sqrt(Double(depth)) : 1
    let a = matrix(rows, depth, fill: true), b = matrix(cols, depth, fill: true)
    let c = matrix(rows, cols)
    let mul = MPSMatrixMultiplication(device: gpu, transposeLeft: false, transposeRight: true,
        resultRows: rows, resultColumns: cols, interiorColumns: depth, alpha: scale, beta: 0)
    var finish: ((MTLCommandBuffer) -> Void)?
    var result = c
    var value: MPSMatrix?
    if attn {
        let v = matrix(cols, depth, fill: true)
        let probs = matrix(rows, cols), out = matrix(rows, depth)
        let normalize = MPSMatrixSoftMax(device: gpu)
        let weighted = MPSMatrixMultiplication(device: gpu, resultRows: rows,
            resultColumns: depth, interiorColumns: cols)
        finish = { cmd in
            normalize.encode(commandBuffer: cmd, inputMatrix: c, resultMatrix: probs)
            weighted.encode(commandBuffer: cmd, leftMatrix: probs, rightMatrix: v, resultMatrix: out)
        }
        value = v
        result = out
    }
    let ns = time { cmd in
        mul.encode(commandBuffer: cmd, leftMatrix: a, rightMatrix: b, resultMatrix: c)
        finish?(cmd)
    }
    // Independent scalar calculation at three locations after the last sample.
    func cell(_ m: MPSMatrix, _ r: Int, _ j: Int) -> Double {
        Double(m.data.contents().assumingMemoryBound(to: Float16.self)[r * m.columns + j])
    }
    var checks: [[Double]] = []
    for t in 0..<3 {
        let r = t * (rows - 1) / 2, j = t * (result.columns - 1) / 2
        func dot(_ col: Int) -> Double {
            var x = 0.0
            for k in 0..<depth { x += cell(a, r, k) * cell(b, col, k) }
            return x * scale
        }
        var reference = dot(j)
        if let v = value {
            var sum = 0.0, weighted = 0.0
            for i in 0..<cols {
                let p = exp(dot(i))
                sum += p
                weighted += p * cell(v, i, j)
            }
            reference = weighted / sum
        }
        let observed = cell(result, r, j)
        guard abs(observed - reference) < (attn ? 0.0001 : 0.005)
        else { stop("FP16 mismatch for \(role): \(observed) vs \(reference)") }
        checks.append([reference, observed])
    }
    return ["case": "\(role)-\(rows)-\(depth)-\(cols)", "ns": ns, "checks": checks]
}

typealias Shape = (String, Int, Int, Int)
let full: [Shape] = [
    ("read", 96, 0, 0), ("read", 192, 0, 0), ("read", 320, 0, 0),
    ("dense", 1536, 1536, 1536), ("dense", 2048, 2048, 2048), ("dense", 2560, 2560, 2560),
    ("decode", 16, 3072, 4096), ("decode", 32, 3072, 4096), ("decode", 64, 3072, 4096),
    ("prefill", 256, 3072, 4096), ("prefill", 512, 3072, 4096), ("prefill", 768, 3072, 4096),
    ("attention", 32, 128, 1024), ("attention", 96, 128, 2048), ("attention", 160, 128, 3072),
    ("control", 1, 4096, 6144), ("control", 24, 4096, 6144), ("control", 384, 4096, 6144),
]
let mini: [Shape] = [("read", 8, 0, 0), ("dense", 128, 128, 128), ("attention", 8, 128, 128)]
let cases = smoke ? mini : full
let observations = cases.indices.map { i in
    autoreleasepool {
        let (kind, m, k, n) = cases[(i * 5 + 6 * run) % cases.count]
        return kind == "read" ? stream(m) : projection(kind, m, k, n)
    }
}
let record: [String: Any] = [
    "run": run, "gpu": gpu.name, "gpu_cores": cores, "devices": devices, "unified": gpu.hasUnifiedMemory,
    "physical": host.physicalMemory, "recommended": gpu.recommendedMaxWorkingSetSize,
    "os": host.operatingSystemVersionString, "warmups": smoke ? 1 : 3, "samples": observations,
]
let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
print(String(decoding: data, as: UTF8.self))

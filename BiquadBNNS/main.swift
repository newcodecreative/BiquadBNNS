import Foundation

// MARK: - Filter Coefficients
// Low-pass Butterworth filter: 1000Hz cutoff, 44100Hz sample rate.
// Computed via the bilinear transform with Q = 0.707 (maximally flat).
//
// The raw a0 coefficient normalizes all others before they are passed
// to the filter — this is standard biquad practice.

let sampleRate: Double = 44100
let cutoff: Double     = 1000
let q: Double          = 0.707  // Butterworth

let w0    = 2 * Double.pi * cutoff / sampleRate
let cosW0 = cos(w0)
let alpha = sin(w0) / (2 * q)

let rawB0 = Float((1 - cosW0) / 2)
let rawB1 = Float(1 - cosW0)
let rawB2 = Float((1 - cosW0) / 2)
let rawA0 = Float(1 + alpha)
let rawA1 = Float(-2 * cosW0)
let rawA2 = Float(1 - alpha)

// Normalize by a0
let nb0 = rawB0 / rawA0
let nb1 = rawB1 / rawA0
let nb2 = rawB2 / rawA0
let na1 = rawA1 / rawA0
let na2 = rawA2 / rawA0

// MARK: - Test 1: Sample-Accurate Comparison
// Runs both filters over a 440Hz sine wave and measures the maximum
// per-sample difference. A result at or near zero confirms the BNNSGraph
// implementation is mathematically identical to the reference.

let numSamples = 1024
let signal = (0..<numSamples).map { i in
    Float(sin(2 * Double.pi * 440 * Double(i) / sampleRate))
}

var refFilter  = ReferenceBiquad(b0: nb0, b1: nb1, b2: nb2, a1: na1, a2: na2)
let bnnsFilter = BNNSBiquad(b0: nb0, b1: nb1, b2: nb2, a1: na1, a2: na2)

var maxDiff: Float = 0

for sample in signal {
    let refOut  = refFilter.process(sample)
    let bnnsOut = bnnsFilter.process(sample)
    let diff    = abs(refOut - bnnsOut)
    if diff > maxDiff { maxDiff = diff }
}

print("--- Test 1: Sample Accuracy ---")
print("Max sample difference: \(maxDiff)")
print(maxDiff < 1e-5 ? "✅ PASS — outputs match within tolerance" : "❌ FAIL — outputs differ")
print("")

// MARK: - Test 2: Frequency Response Sweep
// Sweeps 100 logarithmically spaced frequencies from 20Hz to 20kHz.
// At each frequency, both filters run for 2048 samples to reach steady
// state, then RMS amplitude is measured over the final 512 samples.
// Results are written to a CSV for plotting.

print("--- Test 2: Frequency Response Sweep ---")

let sweepCount    = 100
let sweepSamples  = 2048
let captureSamples = 512

let freqs = (0..<sweepCount).map { i in
    Float(20 * pow(Double(20000) / Double(20), Double(i) / Double(sweepCount - 1)))
}

var csvLines = ["frequency,reference,bnns"]

for freq in freqs {
    var refSweep  = ReferenceBiquad(b0: nb0, b1: nb1, b2: nb2, a1: na1, a2: na2)
    let bnnsSweep = BNNSBiquad(b0: nb0, b1: nb1, b2: nb2, a1: na1, a2: na2)

    var refAmps: [Float]  = []
    var bnnsAmps: [Float] = []

    for i in 0..<sweepSamples {
        let s = Float(sin(2 * Double.pi * Double(freq) * Double(i) / sampleRate))
        let r = refSweep.process(s)
        let b = bnnsSweep.process(s)
        if i >= sweepSamples - captureSamples {
            refAmps.append(r)
            bnnsAmps.append(b)
        }
    }

    let refRMS  = sqrt(refAmps.map  { $0 * $0 }.reduce(0, +) / Float(captureSamples))
    let bnnsRMS = sqrt(bnnsAmps.map { $0 * $0 }.reduce(0, +) / Float(captureSamples))
    csvLines.append("\(freq),\(refRMS),\(bnnsRMS)")
}

let csvPath = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Desktop/biquad_response.csv")
try! csvLines.joined(separator: "\n").write(to: csvPath, atomically: true, encoding: .utf8)
print("CSV written to Desktop/biquad_response.csv")
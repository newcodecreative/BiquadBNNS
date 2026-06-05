# BiquadBNNS

A proof-of-concept demonstrating a Direct Form I biquad filter implemented
using Apple's BNNSGraphBuilder API, validated against a plain Swift reference
implementation.

## Background

BNNSGraphBuilder (introduced at WWDC 2025) is a Swift API for defining graphs
of operations that execute via Apple's BNNS (Basic Neural Network Subroutines)
engine — part of the Accelerate framework. It is designed for real-time,
low-latency use cases such as audio processing.

BNNSGraph is feedforward by design: it has no internal memory between
executions. A biquad filter is a recursive (IIR) structure — its output depends
on previous outputs. This project explores whether BNNSGraph can express that
structure, and validates that the result is sample-accurate.

The answer: yes, by managing the four delay state values (x1, x2, y1, y2)
externally in Swift and injecting them as inputs on every call. The graph itself
computes only the stateless difference equation.

## The Difference Equation
y[n] = b0·x[n] + b1·x[n-1] + b2·x[n-2] - a1·y[n-1] - a2·y[n-2]
## Project Structure
BiquadBNNS/
├── ReferenceBiquad.swift   — plain Swift biquad (ground truth)
├── BNNSBiquad.swift        — BNNSGraphBuilder implementation
└── main.swift              — validation tests and frequency response sweep
## Validation

Two tests run on launch:

**Test 1 — Sample accuracy**
Runs a 440Hz sine wave through both filters with identical coefficients.
Computes the maximum per-sample difference. Result: 0.0.

**Test 2 — Frequency response sweep**
Sweeps 100 logarithmically spaced frequencies from 20Hz to 20kHz.
Measures steady-state RMS amplitude from both filters at each frequency.
Writes results to `~/Desktop/biquad_response.csv` for plotting.
Both curves are identical.

## Requirements

- Xcode 26 or later
- macOS 26 or later
- Apple Silicon Mac (arm64)

## Usage

Open `BiquadBNNS.xcodeproj` in Xcode and press Cmd+R.
Results print to the console. CSV is written to the Desktop.

## Key Observation

The coefficients are captured from Swift scope directly into the graph closure
as constants — no external coefficient passing needed at runtime. This is one
of the practical benefits of BNNSGraphBuilder over the file-based CoreML API.

## Context

This experiment was prompted by a suggestion from Simon Gladman (Apple,
Vector and Numerics Group) following his WWDC 2025 session
[What's new in BNNS Graph](https://developer.apple.com/videos/play/wwdc2025/276/).
The session demonstrated BNNSGraphBuilder using a Bitcrusher audio effect.
This project extends that idea to a classical recursive DSP primitive.
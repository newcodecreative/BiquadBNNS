import Foundation

/// A straightforward Direct Form I biquad filter implementation in plain Swift.
/// This serves as the ground-truth reference for validating the BNNSGraph implementation.
///
/// The difference equation:
///   y[n] = b0·x[n] + b1·x[n-1] + b2·x[n-2] - a1·y[n-1] - a2·y[n-2]
///
/// Coefficients should be pre-normalized by a0 before passing to init.
struct ReferenceBiquad {

    // MARK: - Coefficients
    let b0, b1, b2: Float   // feedforward (input) coefficients
    let a1, a2: Float       // feedback (output) coefficients, normalized by a0

    // MARK: - Delay State
    private var x1: Float = 0  // x[n-1]
    private var x2: Float = 0  // x[n-2]
    private var y1: Float = 0  // y[n-1]
    private var y2: Float = 0  // y[n-2]

    // MARK: - Init
    init(b0: Float, b1: Float, b2: Float, a1: Float, a2: Float) {
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
    }

    // MARK: - Processing
    /// Process a single sample and return the filtered output.
    /// State is updated internally after each call.
    mutating func process(_ sample: Float) -> Float {
        let yn = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = sample
        y2 = y1
        y1 = yn
        return yn
    }

    /// Reset all delay state to zero (e.g. on stream discontinuity).
    mutating func reset() {
        x1 = 0; x2 = 0; y1 = 0; y2 = 0
    }
}
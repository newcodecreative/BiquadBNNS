import Accelerate

/// A Direct Form I biquad filter implemented using Apple's BNNSGraphBuilder API.
///
/// This demonstrates that BNNSGraph can express a recursive DSP structure —
/// a second-order IIR filter — despite the framework being feedforward by design.
///
/// The key insight: BNNSGraph has no internal memory between executions.
/// The four delay state values (x1, x2, y1, y2) are stored externally in Swift
/// and passed into the graph as inputs on every call. The graph itself is a
/// purely stateless computation of the difference equation:
///
///   y[n] = b0·x[n] + b1·x[n-1] + b2·x[n-2] - a1·y[n-1] - a2·y[n-2]
///
/// Coefficients should be pre-normalized by a0 before passing to init.
/// The context is created once at init and reused for every sample.
class BNNSBiquad {

    // MARK: - BNNSGraph Context
    /// The compiled graph context. Created once, executed per sample.
    private var context: BNNSGraph.Context?

    // MARK: - Delay State (managed externally to the graph)
    private var x1: Float = 0  // x[n-1]
    private var x2: Float = 0  // x[n-2]
    private var y1: Float = 0  // y[n-1]
    private var y2: Float = 0  // y[n-2]

    // MARK: - Coefficients
    let b0, b1, b2: Float   // feedforward (input) coefficients
    let a1, a2: Float       // feedback (output) coefficients, normalized by a0

    // MARK: - Init
    init(b0: Float, b1: Float, b2: Float, a1: Float, a2: Float) {
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2

        // Build the graph once. The closure defines the difference equation
        // as a series of tensor operations. Coefficients are captured from
        // Swift scope as constants — a key benefit of BNNSGraphBuilder.
        context = try? BNNSGraph.makeContext { builder in

            // Inputs: current sample + four delay state values
            let xn  = builder.argument(name: "xn",  dataType: Float.self, shape: [1])
            let x1i = builder.argument(name: "x1",  dataType: Float.self, shape: [1])
            let x2i = builder.argument(name: "x2",  dataType: Float.self, shape: [1])
            let y1i = builder.argument(name: "y1",  dataType: Float.self, shape: [1])
            let y2i = builder.argument(name: "y2",  dataType: Float.self, shape: [1])

            // Coefficients as graph constants, captured from Swift scope
            let B0: BNNSGraph.Builder.Tensor<Float> = builder.constant(values: [b0], shape: [1])
            let B1: BNNSGraph.Builder.Tensor<Float> = builder.constant(values: [b1], shape: [1])
            let B2: BNNSGraph.Builder.Tensor<Float> = builder.constant(values: [b2], shape: [1])
            let A1: BNNSGraph.Builder.Tensor<Float> = builder.constant(values: [a1], shape: [1])
            let A2: BNNSGraph.Builder.Tensor<Float> = builder.constant(values: [a2], shape: [1])

            // Direct Form I difference equation expressed as tensor arithmetic
            let yn = B0 * xn + B1 * x1i + B2 * x2i - A1 * y1i - A2 * y2i

            return [yn]
        }
    }

    // MARK: - Processing
    /// Process a single sample and return the filtered output.
    /// Delay state is managed in Swift and injected into the graph on each call.
    func process(_ sample: Float) -> Float {
        guard let context else { return 0 }

        // Allocate argument tensors from the context's argument list.
        // BNNSGraph orders arguments: outputs first, then inputs.
        var argTensors = context.argumentNames().map {
            context.tensor(argument: $0, fillKnownDynamicShapes: false)!
        }

        argTensors[0].allocate(as: Float.self, count: 1)                    // yn (output)
        argTensors[1].allocate(initializingFrom: [sample] as [Float])       // xn
        argTensors[2].allocate(initializingFrom: [x1] as [Float])           // x[n-1]
        argTensors[3].allocate(initializingFrom: [x2] as [Float])           // x[n-2]
        argTensors[4].allocate(initializingFrom: [y1] as [Float])           // y[n-1]
        argTensors[5].allocate(initializingFrom: [y2] as [Float])           // y[n-2]

        try? context.executeFunction(arguments: &argTensors)

        // Read output and advance delay state
        let yn = argTensors[0].makeArray(of: Float.self)[0]
        x2 = x1;  x1 = sample
        y2 = y1;  y1 = yn
        return yn
    }

    /// Reset all delay state to zero (e.g. on stream discontinuity).
    func reset() {
        x1 = 0; x2 = 0; y1 = 0; y2 = 0
    }
}
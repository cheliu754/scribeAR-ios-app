import Accelerate

/// A Wiener filter that estimates steady noise from the quietest moments
/// within about 1.5 s.
struct NoiseReducer: Sendable {
    static let shared = NoiseReducer()

    private static let frameLength = 512
    private static let hopLength = 128
    private static let binCount = frameLength / 2 + 1
    private static let smoothingFrames = 9
    private static let noiseFrames = 187
    /// The quietest moments underestimate the noise by about this factor.
    private static let noiseBias: Float = 1.8
    /// Keeping some noise avoids musical artifacts.
    private static let minimumGain: Float = 0.1

    /// Periodic Hann window.
    private let window: [Float]
    /// Windowed DFT bases and their inverse, `frameLength` x `binCount` and
    /// `binCount` x `frameLength`.
    private let cosines: [Float]
    private let sines: [Float]
    private let inverseCosines: [Float]
    private let inverseSines: [Float]

    private init() {
        let length = Self.frameLength, bins = Self.binCount
        let window = (0..<length).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(length)) }
        let sum = window.reduce(0, +)
        var cosines = [Float](repeating: 0, count: length * bins)
        var sines = cosines, inverseCosines = cosines, inverseSines = cosines
        for n in 0..<length {
            for k in 0..<bins {
                let phase = 2 * Double.pi * Double((n * k) % length) / Double(length)
                cosines[n * bins + k] = Float(window[n] * cos(phase) / sum)
                sines[n * bins + k] = Float(-window[n] * sin(phase) / sum)
                let scale = (k == 0 || k == bins - 1 ? 1 : 2) / Double(length) * sum * window[n]
                inverseCosines[k * length + n] = Float(scale * cos(phase))
                inverseSines[k * length + n] = Float(-scale * sin(phase))
            }
        }
        self.window = window.map(Float.init)
        self.cosines = cosines
        self.sines = sines
        self.inverseCosines = inverseCosines
        self.inverseSines = inverseSines
    }

    func reduceNoise(in samples: [Float]) -> [Float] {
        guard !samples.isEmpty else { return samples }
        let length = Self.frameLength, hop = Self.hopLength, bins = Self.binCount
        let frameCount = (samples.count + hop - 1) / hop + 1
        var padded = [Float](repeating: 0, count: (frameCount - 1) * hop + length)
        padded.replaceSubrange(length / 2..<length / 2 + samples.count, with: samples)

        var frames = [Float]()
        frames.reserveCapacity(frameCount * length)
        for frame in 0..<frameCount { frames += padded[frame * hop..<frame * hop + length] }
        var real = Self.multiply(frames, cosines, rows: frameCount, inner: length, columns: bins)
        var imaginary = Self.multiply(frames, sines, rows: frameCount, inner: length, columns: bins)

        let gains = Self.gains(power: vDSP.add(vDSP.square(real), vDSP.square(imaginary)), frameCount: frameCount)
        vDSP.multiply(real, gains, result: &real)
        vDSP.multiply(imaginary, gains, result: &imaginary)

        let cleaned = vDSP.add(
            Self.multiply(real, inverseCosines, rows: frameCount, inner: bins, columns: length),
            Self.multiply(imaginary, inverseSines, rows: frameCount, inner: bins, columns: length))
        var output = [Float](repeating: 0, count: padded.count)
        var weight = output
        let squaredWindow = vDSP.square(window)
        for frame in 0..<frameCount {
            for n in 0..<length {
                output[frame * hop + n] += cleaned[frame * length + n]
                weight[frame * hop + n] += squaredWindow[n]
            }
        }
        return (length / 2..<length / 2 + samples.count).map { output[$0] / weight[$0] }
    }

    /// The gain for each `[frame][bin]`.
    private static func gains(power: [Float], frameCount: Int) -> [Float] {
        var gains = [Float](repeating: 1, count: power.count)
        for bin in 0..<binCount {
            let row = (0..<frameCount).map { power[$0 * binCount + bin] }
            let smooth = filter(row, length: smoothingFrames, with: vDSP.mean)
            let noise = filter(filter(smooth, length: noiseFrames, with: vDSP.minimum), length: noiseFrames, with: vDSP.mean)
            // Decision-directed estimate of the signal-to-noise ratio.
            var previous: Float = 1
            for frame in 0..<frameCount {
                let ratio = row[frame] / (noise[frame] * noiseBias + 1e-12)
                let estimate = 0.98 * previous + 0.02 * max(ratio - 1, 0)
                let gain = max(estimate / (1 + estimate), minimumGain)
                gains[frame * binCount + bin] = gain
                previous = gain * gain * ratio
            }
        }
        return gains
    }

    /// Applies `operation` to a centered window, mirroring the signal at its ends.
    private static func filter(
        _ values: [Float], length: Int, with operation: (ArraySlice<Float>) -> Float
    ) -> [Float] {
        let half = length / 2, count = values.count
        let mirrored = (-half..<count + half).map { index in
            let wrapped = ((index % (2 * count)) + 2 * count) % (2 * count)
            return values[wrapped < count ? wrapped : 2 * count - 1 - wrapped]
        }
        return (0..<count).map { operation(mirrored[$0..<$0 + length]) }
    }

    private static func multiply(_ a: [Float], _ b: [Float], rows: Int, inner: Int, columns: Int) -> [Float] {
        var result = [Float](repeating: 0, count: rows * columns)
        vDSP_mmul(a, 1, b, 1, &result, 1, vDSP_Length(rows), vDSP_Length(columns), vDSP_Length(inner))
        return result
    }
}

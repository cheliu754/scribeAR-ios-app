import Accelerate
import Foundation

/// Computes the 128 x 3000 log-mel features Whisper large-v3 was trained on.
///
/// Equivalent to `log_mel_spectrogram` in openai/whisper. The 400-point DFT is
/// a matrix product because vDSP has no setup for that length.
public struct WhisperFeatureExtractor: Sendable {
    public static let sampleRate = 16_000
    public static let sampleCount = 480_000
    public static let featureCount = 128
    public static let frameCount = 3_000

    private static let frameLength = 400
    private static let hopLength = 160
    private static let binCount = frameLength / 2 + 1

    /// `featureCount` x `binCount`, from openai/whisper's mel_filters.npz.
    private let melFilters: [Float]
    /// Windowed DFT bases, `frameLength` x `binCount`.
    private let cosines: [Float]
    private let sines: [Float]

    public init() throws {
        guard let url = Bundle.module.url(forResource: "mel_filters_128", withExtension: "f32") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let data = try Data(contentsOf: url)
        guard data.count == Self.featureCount * Self.binCount * MemoryLayout<Float>.size else {
            throw CocoaError(.fileReadCorruptFile)
        }
        melFilters = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        var cosines = [Float](repeating: 0, count: Self.frameLength * Self.binCount)
        var sines = cosines
        for n in 0..<Self.frameLength {
            // Periodic Hann window, as in torch.hann_window.
            let window = 0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(Self.frameLength))
            for k in 0..<Self.binCount {
                let phase = 2 * Double.pi * Double((n * k) % Self.frameLength) / Double(Self.frameLength)
                cosines[n * Self.binCount + k] = Float(window * cos(phase))
                sines[n * Self.binCount + k] = Float(window * sin(phase))
            }
        }
        self.cosines = cosines
        self.sines = sines
    }

    /// Returns features in `[mel][frame]` order for the last 30 s of 16 kHz
    /// mono audio, zero-padded at the end when there is less.
    public func features(from samples: [Float]) -> [Float] {
        let frames = centeredFrames(of: samples.suffix(Self.sampleCount))
        let spectrumCount = Self.frameCount * Self.binCount

        var real = [Float](repeating: 0, count: spectrumCount)
        var imaginary = real
        let rows = vDSP_Length(Self.frameCount)
        let bins = vDSP_Length(Self.binCount)
        vDSP_mmul(frames, 1, cosines, 1, &real, 1, rows, bins, vDSP_Length(Self.frameLength))
        vDSP_mmul(frames, 1, sines, 1, &imaginary, 1, rows, bins, vDSP_Length(Self.frameLength))

        // power = real^2 + imaginary^2, then transposed to bins x frames.
        var power = [Float](repeating: 0, count: spectrumCount)
        vDSP_vmma(real, 1, real, 1, imaginary, 1, imaginary, 1, &power, 1, vDSP_Length(spectrumCount))
        var transposed = [Float](repeating: 0, count: spectrumCount)
        vDSP_mtrans(power, 1, &transposed, 1, bins, rows)

        let melCount = Self.featureCount * Self.frameCount
        var mel = [Float](repeating: 0, count: melCount)
        vDSP_mmul(melFilters, 1, transposed, 1, &mel, 1, vDSP_Length(Self.featureCount), rows, bins)

        let logMel = vForce.log10(vDSP.threshold(mel, to: 1e-10, with: .clampToThreshold))
        let floor = vDSP.maximum(logMel) - 8
        return vDSP.divide(vDSP.add(4, vDSP.threshold(logMel, to: floor, with: .clampToThreshold)), 4)
    }

    /// Frames centred on multiples of the hop, with the padded audio reflected
    /// at both ends. Windowing is folded into the DFT bases.
    private func centeredFrames(of samples: ArraySlice<Float>) -> [Float] {
        let pad = Self.frameLength / 2
        var padded = [Float](repeating: 0, count: Self.sampleCount + 2 * pad)
        padded.replaceSubrange(pad..<(pad + samples.count), with: samples)
        let last = pad + Self.sampleCount - 1
        for offset in 1...pad {
            padded[pad - offset] = padded[pad + offset]
            padded[last + offset] = padded[last - offset]
        }

        var frames = [Float](repeating: 0, count: Self.frameCount * Self.frameLength)
        for frame in 0..<Self.frameCount {
            let start = frame * Self.hopLength
            frames.replaceSubrange(
                (frame * Self.frameLength)..<((frame + 1) * Self.frameLength),
                with: padded[start..<(start + Self.frameLength)]
            )
        }
        return frames
    }
}

import AVFAudio
import Foundation

/// Receives capture buffers on the audio thread and hands them on as 16 kHz
/// mono samples. The audio itself is never scaled or clipped.
public final class SpeechAudioIngest: @unchecked Sendable {
    private let lock = NSLock()
    private var resampler: SpeechResampler?
    private var samples: [Float] = []

    public init() {}

    /// Accepts buffers of any format; a new one starts after a route change.
    public func append(_ buffer: AVAudioPCMBuffer) throws {
        try lock.withLock {
            if resampler?.inputFormat != buffer.format {
                samples += try resampler?.finish() ?? []
                resampler = try SpeechResampler(inputFormat: buffer.format)
            }
            samples += try resampler?.convert(buffer) ?? []
        }
    }

    /// Takes everything received since the last call.
    public func drain() -> [Float] {
        lock.withLock {
            defer { samples = [] }
            return samples
        }
    }

    /// Ends the stream and takes what is left, including the resampler's tail.
    public func finish() throws -> [Float] {
        try lock.withLock {
            defer {
                samples = []
                resampler = nil
            }
            return try samples + (resampler?.finish() ?? [])
        }
    }
}

/// Measures buffers for the waveform. The gain affects only the reading.
public final class AudioLevelMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var storedGain: Float = 1

    public init() {}

    public var gain: Float {
        get { lock.withLock { storedGain } }
        set { lock.withLock { storedGain = newValue } }
    }

    /// Loudness from 0.04 (silence) to 1, linear in decibels.
    public func level(of buffer: AVAudioPCMBuffer) -> Float {
        guard let data = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return 0.04 }
        var sum: Float = 0
        for index in 0..<Int(buffer.frameLength) {
            let sample = data[index * buffer.stride]
            sum += sample * sample
        }
        let rms = gain * (sum / Float(buffer.frameLength)).squareRoot()
        return min(1, max(0.04, (20 * log10(max(rms, 0.000_01)) + 60) / 60))
    }
}

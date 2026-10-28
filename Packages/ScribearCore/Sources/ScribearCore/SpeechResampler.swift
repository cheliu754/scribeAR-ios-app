import AVFAudio

/// Converts capture buffers of one format into 16 kHz mono samples.
///
/// Not thread safe: use it from one thread, in stream order.
public final class SpeechResampler {
    public let inputFormat: AVAudioFormat
    private let monoFormat: AVAudioFormat
    private let converter: AVAudioConverter?

    public init(inputFormat: AVAudioFormat) throws {
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0,
              inputFormat.commonFormat == .pcmFormatFloat32,
              let monoFormat = AVAudioFormat(
                  standardFormatWithSampleRate: inputFormat.sampleRate, channels: 1),
              let outputFormat = AVAudioFormat(
                  standardFormatWithSampleRate: Double(WhisperFeatureExtractor.sampleRate), channels: 1)
        else { throw SpeechResamplerError.unsupportedFormat }

        self.inputFormat = inputFormat
        self.monoFormat = monoFormat
        if inputFormat.sampleRate == outputFormat.sampleRate {
            converter = nil
        } else {
            guard let converter = AVAudioConverter(from: monoFormat, to: outputFormat) else {
                throw SpeechResamplerError.unsupportedFormat
            }
            converter.sampleRateConverterQuality = AVAudioQuality.high.rawValue
            self.converter = converter
        }
    }

    /// Returns the samples available so far; the converter holds back a few
    /// milliseconds until the next call or `finish()`.
    public func convert(_ buffer: AVAudioPCMBuffer) throws -> [Float] {
        let mono = try mixDown(buffer)
        guard let converter else { return Self.samples(in: mono) }
        return try run(converter, input: mono)
    }

    /// Returns what the converter still holds. Call once, at the end.
    public func finish() throws -> [Float] {
        guard let converter else { return [] }
        return try run(converter, input: nil)
    }

    private func run(_ converter: AVAudioConverter, input: AVAudioPCMBuffer?) throws -> [Float] {
        let ratio = converter.outputFormat.sampleRate / converter.inputFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(input?.frameLength ?? 0) * ratio) + 1_024
        guard let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity) else {
            throw SpeechResamplerError.conversionFailed
        }
        var pending = input
        var failure: NSError?
        let status = converter.convert(to: output, error: &failure) { _, state in
            defer { pending = nil }
            state.pointee = pending != nil ? .haveData : input == nil ? .endOfStream : .noDataNow
            return pending
        }
        if status == .error { throw failure ?? SpeechResamplerError.conversionFailed }
        return Self.samples(in: output)
    }

    /// Averages the channels. AVAudioConverter would keep only the first.
    private func mixDown(_ buffer: AVAudioPCMBuffer) throws -> AVAudioPCMBuffer {
        let channelCount = Int(buffer.format.channelCount)
        if channelCount == 1 { return buffer }
        guard let mono = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: buffer.frameLength),
              let source = buffer.floatChannelData, let target = mono.floatChannelData?[0]
        else { throw SpeechResamplerError.conversionFailed }
        mono.frameLength = buffer.frameLength
        let stride = buffer.stride
        for frame in 0..<Int(buffer.frameLength) {
            var sum: Float = 0
            for channel in 0..<channelCount { sum += source[channel][frame * stride] }
            target[frame] = sum / Float(channelCount)
        }
        return mono
    }

    private static func samples(in buffer: AVAudioPCMBuffer) -> [Float] {
        guard let data = buffer.floatChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    }
}

public enum SpeechResamplerError: LocalizedError {
    case unsupportedFormat
    case conversionFailed

    public var errorDescription: String? {
        switch self {
        case .unsupportedFormat: "The microphone did not provide a supported audio format."
        case .conversionFailed: "The microphone audio could not be converted to 16 kHz."
        }
    }
}

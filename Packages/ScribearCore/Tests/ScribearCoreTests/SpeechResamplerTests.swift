import AVFAudio
import XCTest
@testable import ScribearCore

final class SpeechResamplerTests: XCTestCase {
    private func tone(rate: Double, channels: AVAudioChannelCount = 1, seconds: Double = 2) -> [AVAudioPCMBuffer] {
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels)!
        let total = Int(rate * seconds)
        return stride(from: 0, to: total, by: 1_024).map { start in
            let count = min(1_024, total - start)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1_024)!
            buffer.frameLength = AVAudioFrameCount(count)
            for channel in 0..<Int(channels) {
                for i in 0..<count {
                    buffer.floatChannelData![channel][i] =
                        Float(sin(2 * Double.pi * 1_000 * Double(start + i) / rate)) * (channel == 0 ? 0.5 : 0)
                }
            }
            return buffer
        }
    }

    private func resample(_ buffers: [AVAudioPCMBuffer]) throws -> [Float] {
        let resampler = try SpeechResampler(inputFormat: buffers[0].format)
        return try buffers.flatMap { try resampler.convert($0) } + resampler.finish()
    }

    /// Amplitude of one frequency over the middle second.
    private func amplitude(of frequency: Double, in samples: [Float]) -> Double {
        var real = 0.0, imaginary = 0.0
        for i in 8_000..<24_000 {
            let phase = 2 * Double.pi * frequency * Double(i) / 16_000
            real += Double(samples[i]) * cos(phase)
            imaginary += Double(samples[i]) * sin(phase)
        }
        return 2 * (real * real + imaginary * imaginary).squareRoot() / 16_000
    }

    func testKeepsPitchAndDurationFromMicrophoneRates() throws {
        for rate in [8_000.0, 24_000, 44_100, 48_000] {
            let samples = try resample(tone(rate: rate))
            XCTAssertEqual(Double(samples.count), 32_000, accuracy: 64, "\(rate)")
            XCTAssertEqual(amplitude(of: 1_000, in: samples), 0.5, accuracy: 0.01, "\(rate)")
            XCTAssertLessThan(amplitude(of: 333, in: samples), 0.01, "\(rate)")
        }
    }

    func testPassesSixteenKilohertzThroughUnchanged() throws {
        let buffers = tone(rate: 16_000)
        let original = buffers.flatMap {
            Array(UnsafeBufferPointer(start: $0.floatChannelData![0], count: Int($0.frameLength)))
        }
        XCTAssertEqual(try resample(buffers), original)
    }

    func testAveragesChannels() throws {
        let samples = try resample(tone(rate: 48_000, channels: 2))
        XCTAssertEqual(amplitude(of: 1_000, in: samples), 0.25, accuracy: 0.01)
    }
}

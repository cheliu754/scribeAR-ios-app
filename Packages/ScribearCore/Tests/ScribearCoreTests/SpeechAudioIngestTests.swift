import AVFAudio
import XCTest
@testable import ScribearCore

final class SpeechAudioIngestTests: XCTestCase {
    private func buffer(rate: Double, count: Int, value: (Int) -> Float) -> AVAudioPCMBuffer {
        let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        for index in 0..<count { buffer.floatChannelData![0][index] = value(index) }
        return buffer
    }

    func testDeliversMicrophoneSamplesUnchangedWhateverTheDisplayGain() throws {
        let input = buffer(rate: 16_000, count: 1_024) { sin(Float($0) * 0.05) * 0.9 }
        let original = Array(UnsafeBufferPointer(start: input.floatChannelData![0], count: 1_024))
        let meter = AudioLevelMeter()
        let quiet = meter.level(of: buffer(rate: 16_000, count: 1_024) { _ in 0.01 })
        meter.gain = 4
        XCTAssertGreaterThan(meter.level(of: buffer(rate: 16_000, count: 1_024) { _ in 0.01 }), quiet)
        _ = meter.level(of: input)

        let ingest = SpeechAudioIngest()
        try ingest.append(input)
        XCTAssertEqual(ingest.drain(), original)
        XCTAssertEqual(ingest.drain(), [])
    }

    func testSurvivesAFormatChangeInTheMiddle() throws {
        let ingest = SpeechAudioIngest()
        for rate in [48_000.0, 16_000, 24_000] {
            for _ in 0..<10 {
                try ingest.append(buffer(rate: rate, count: Int(rate / 10)) { _ in 0.1 })
            }
        }
        XCTAssertEqual(Double(try ingest.finish().count), 48_000, accuracy: 200)
    }
}

import AVFAudio
import XCTest
@testable import ScribearCore

let benchmarkAssets = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .appendingPathComponent("../../../../scribear/BenchmarkAssets")
    .standardized

final class WhisperFeatureExtractorTests: XCTestCase {
    /// The fixtures hold every 25th frame of Hugging Face's reference output.
    func testMatchesReferenceImplementation() throws {
        let extractor = try WhisperFeatureExtractor()
        for name in ["2277-149896-0000", "2277-149896-0001", "2277-149896-0002"] {
            let file = try AVAudioFile(forReading: benchmarkAssets.appendingPathComponent("\(name).wav"))
            let buffer = AVAudioPCMBuffer(
                pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
            try file.read(into: buffer)
            let samples = Array(UnsafeBufferPointer(
                start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            let features = extractor.features(from: samples)
            XCTAssertEqual(features.count, 128 * 3_000)

            let url = try XCTUnwrap(Bundle.module.url(
                forResource: name, withExtension: "f32", subdirectory: "Fixtures"))
            let reference = try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            XCTAssertEqual(reference.count, 128 * 120)
            var worst: Float = 0
            for band in 0..<128 {
                for step in 0..<120 {
                    worst = max(worst, abs(features[band * 3_000 + step * 25] - reference[band * 120 + step]))
                }
            }
            XCTAssertLessThan(worst, 1e-3, name)
        }
    }

    func testKeepsTheMostRecentThirtySeconds() throws {
        let extractor = try WhisperFeatureExtractor()
        let recent = (0..<480_000).map { sin(Float($0 % 1_600) * 0.3) }
        XCTAssertEqual(
            extractor.features(from: [Float](repeating: 0.5, count: 8_000) + recent),
            extractor.features(from: recent)
        )
    }
}

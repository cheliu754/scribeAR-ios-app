import XCTest
@testable import ScribearCore

final class StreamingTests: XCTestCase {
    private func noise(_ seconds: Double, amplitude: Float, seed: UInt64 = 1) -> [Float] {
        var state = seed
        return (0..<Int(seconds * 16_000)).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return amplitude * (Float(state >> 40) / Float(1 << 23) - 1)
        }
    }

    /// Noise bursts with short soft gaps, like syllables. Sound that never
    /// varies is treated as room noise after a few seconds.
    private func syllables(_ seconds: Double) -> [Float] {
        (0..<Int((seconds / 0.3).rounded())).flatMap { _ in noise(0.21, amplitude: 0.3) + noise(0.09, amplitude: 0.01) }
    }

    private func segments(_ audio: [Float], chunk: Int = 1_024) -> [[Float]] {
        var segmenter = SpeechSegmenter()
        var result: [[Float]] = []
        for start in stride(from: 0, to: audio.count, by: chunk) {
            result += segmenter.append(Array(audio[start..<min(start + chunk, audio.count)]))
        }
        if let last = segmenter.finish() { result.append(last) }
        return result
    }

    func testCutsAtPausesInQuietAndNoisyRooms() {
        for floor in [Float(0.000_5), 0.02] {
            let room = { self.noise($0, amplitude: floor) }
            let speech = { self.noise($0, amplitude: 0.3) }
            let result = segments(room(2) + speech(3) + room(1.5) + speech(2) + room(1.5))
            XCTAssertEqual(result.count, 2)
            // Speech plus up to 0.6 s before it and the 0.9 s pause after it.
            XCTAssertEqual(Double(result[0].count) / 16_000, 4.5, accuracy: 0.1)
            XCTAssertEqual(Double(result[1].count) / 16_000, 3.5, accuracy: 0.1)
        }
    }

    func testIgnoresSilenceAndSteadyNoise() {
        XCTAssertTrue(segments([Float](repeating: 0, count: 160_000)).isEmpty)
        XCTAssertTrue(segments(noise(10, amplitude: 0.05)).isEmpty)
    }

    func testCutsLongSpeechAtAQuietMomentWithoutLosingAudio() {
        let gap = noise(0.15, amplitude: 0.000_5)
        let audio = noise(1, amplitude: 0.000_5) + syllables(15) + gap + syllables(12)
        let result = segments(audio)
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(Double(result[0].count) / 16_000, 15.75, accuracy: 0.3)
        let joined = Array(result.joined())
        XCTAssertEqual(joined.count, audio.count, accuracy: 16_000)
        XCTAssertTrue(joined == audio.suffix(joined.count), "audio was lost or reordered at the cut")
    }

    func testChunkSizeDoesNotChangeTheCuts() {
        let audio = noise(1, amplitude: 0.001) + noise(3, amplitude: 0.3) + noise(1, amplitude: 0.001)
        XCTAssertEqual(segments(audio, chunk: 341), segments(audio, chunk: 4_096))
    }

    func testPreviewsStayTentativeAndEachSegmentIsCommittedOnce() async throws {
        // Names a segment by its length, as a stand-in for a real recognizer
        // that revises its guess while the segment grows. Lengths include 1.5 s
        // of lead-in and pause.
        let transcriber = StreamingTranscriber { "w\($0.count / 16_000)" }
        let audio = noise(1, amplitude: 0.001) + noise(5, amplitude: 0.3)
            + noise(1, amplitude: 0.001) + noise(3, amplitude: 0.3) + noise(1, amplitude: 0.001)
        var updates: [TranscriptUpdate] = []
        for start in stride(from: 0, to: audio.count, by: 1_600) {
            let chunk = Array(audio[start..<min(start + 1_600, audio.count)])
            if let update = try await transcriber.append(chunk) { updates.append(update) }
        }
        let final = try await transcriber.finish()
        XCTAssertEqual(final.text, "w6 w4")
        XCTAssertTrue(updates.contains { $0.committed.isEmpty && !$0.tentative.isEmpty })
        for (old, new) in zip(updates, updates.dropFirst()) {
            XCTAssertTrue(new.committed.hasPrefix(old.committed))
        }
    }
}

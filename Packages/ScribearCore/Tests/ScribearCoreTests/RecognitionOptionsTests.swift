import Accelerate
import XCTest
@testable import ScribearCore

final class RecognitionOptionsTests: XCTestCase {
    func testDropsLoopsAndUnlikelyTextButKeepsSpeech() {
        let options = RecognitionOptions()
        let speech = "He was in a fevered state of mind owing to the blight his wife's action threatened to cast upon his entire future."
        XCTAssertEqual(options.filter(speech, meanLogProbability: -0.2), speech)
        XCTAssertEqual(options.filter("Yes.", meanLogProbability: -0.6), "Yes.")
        XCTAssertEqual(options.filter("I'm going to make a little bit more of a sauce.", meanLogProbability: -2), "")
        XCTAssertEqual(options.filter(String(repeating: "G-", count: 100), meanLogProbability: -0.1), "")

        var off = options
        off.rejectsUnlikelyText = false
        XCTAssertEqual(off.filter("so", meanLogProbability: -3), "so")
    }

    func testNoiseReductionLowersSteadyNoiseAndKeepsLoudSound() {
        var generator = SystemRandomNumberGenerator()
        let noise = (0..<64_000).map { _ in Float.random(in: -0.01...0.01, using: &generator) }
        var input = noise
        for n in 24_000..<32_000 { input[n] += 0.3 * sin(2 * .pi * 440 * Float(n) / 16_000) }

        var options = RecognitionOptions()
        XCTAssertEqual(options.prepare(input), input)
        options.noiseReduction = true
        let output = options.prepare(input)

        XCTAssertEqual(output.count, input.count)
        func level(_ samples: [Float], _ range: Range<Int>) -> Float { 20 * log10(vDSP.rootMeanSquare(samples[range])) }
        XCTAssertLessThan(level(output, 40_000..<60_000), level(input, 40_000..<60_000) - 8)
        XCTAssertEqual(level(output, 26_000..<30_000), level(input, 26_000..<30_000), accuracy: 0.5)
        XCTAssertEqual(options.prepare([]), [])
        XCTAssertEqual(options.prepare([0.1]).count, 1)
    }
}

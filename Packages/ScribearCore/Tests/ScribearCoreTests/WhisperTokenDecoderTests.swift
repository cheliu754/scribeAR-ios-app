import XCTest
@testable import ScribearCore

final class WhisperTokenDecoderTests: XCTestCase {
    func testDecodesWordsApostrophesAndSpecialTokens() throws {
        let url = benchmarkAssets.appendingPathComponent("whisper-large-v3-vocab.json")
        let data = try Data(contentsOf: url)
        let ids = try JSONDecoder().decode([String: Int32].self, from: data)
        let decoder = try WhisperTokenDecoder(vocabulary: data)
        let tokens = try ["ĠIt", "'s", "Ġa"].map { try XCTUnwrap(ids[$0]) }
        XCTAssertEqual(decoder.decode(tokens + [WhisperTokens.endOfText, WhisperTokens.noTimestamps]), "It's a")
    }

    func testJoinsBytesSplitAcrossTokens() throws {
        // "é" is C3 A9; byte-level BPE writes those bytes as "Ã" and "©".
        let decoder = try WhisperTokenDecoder(vocabulary: Data(#"{"caf":0,"Ã":1,"©":2,"Ġnoir":3}"#.utf8))
        XCTAssertEqual(decoder.decode([0, 1, 2, 3]), "café noir")
    }

    func testRejectsAnUnreadableVocabulary() {
        XCTAssertThrowsError(try WhisperTokenDecoder(vocabulary: Data("not json".utf8)))
    }

    func testMostLikelyTokenAndItsLogProbability() {
        let (token, logProbability) = mostLikelyToken(in: [0, 2, 1])
        XCTAssertEqual(token, 1)
        XCTAssertEqual(logProbability, -0.4076, accuracy: 1e-4)
    }
}

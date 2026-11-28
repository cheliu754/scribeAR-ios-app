import Accelerate
import Foundation

/// Special token IDs of the large-v3 family (including turbo).
///
/// large-v3 added a language, so every ID after the language block is one
/// higher than in large-v2: 50359 is `<|translate|>` here, not transcribe.
public enum WhisperTokens {
    public static let endOfText: Int32 = 50257
    public static let startOfTranscript: Int32 = 50258
    public static let english: Int32 = 50259
    public static let transcribe: Int32 = 50360
    public static let noTimestamps: Int32 = 50364

    public static let englishPrompt = [startOfTranscript, english, transcribe, noTimestamps]
}

/// Turns Whisper token IDs back into text.
public struct WhisperTokenDecoder: Sendable {
    private let tokenBytes: [Int32: [UInt8]]

    /// - Parameter vocabulary: The contents of Whisper's `vocab.json`.
    public init(vocabulary: Data) throws {
        let entries = try JSONDecoder().decode([String: Int32].self, from: vocabulary)
        tokenBytes = Dictionary(uniqueKeysWithValues: entries.map { text, id in
            (id, text.unicodeScalars.compactMap { Self.byteForScalar[$0] })
        })
    }

    /// Decodes the ordinary text tokens, skipping special ones. Bytes are
    /// joined before decoding because a character can span several tokens.
    public func decode(_ tokens: some Sequence<Int32>) -> String {
        let bytes = tokens.filter { $0 < WhisperTokens.endOfText }.flatMap { tokenBytes[$0] ?? [] }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Inverse of GPT-2's `bytes_to_unicode`: printable bytes stand for
    /// themselves and the rest are numbered from U+0100.
    private static let byteForScalar: [Unicode.Scalar: UInt8] = {
        var table: [Unicode.Scalar: UInt8] = [:]
        var next: UInt32 = 0x100
        for byte in UInt8.min...UInt8.max {
            switch byte {
            case 0x21...0x7E, 0xA1...0xAC, 0xAE...0xFF:
                table[Unicode.Scalar(byte)] = byte
            default:
                table[Unicode.Scalar(next)!] = byte
                next += 1
            }
        }
        return table
    }()
}

/// The most likely token of one row of logits, and its log probability.
public func mostLikelyToken(in logits: [Float]) -> (token: Int32, logProbability: Float) {
    let (index, maximum) = vDSP.indexOfMaximum(logits)
    let total = vDSP.sum(vForce.exp(vDSP.add(-maximum, logits)))
    return (Int32(index), -log(total))
}

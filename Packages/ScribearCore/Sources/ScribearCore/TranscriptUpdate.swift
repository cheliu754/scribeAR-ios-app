import Foundation

/// What a recognizer has heard so far in one recording.
public struct TranscriptUpdate: Equatable, Sendable {
    /// Final text. It only ever grows.
    public private(set) var committed = ""
    /// The recognizer's current guess for the audio after `committed`. Each
    /// update replaces it whole.
    public var tentative = ""

    public init() {}

    public var text: String {
        Self.join(committed, tentative)
    }

    /// Moves final text into `committed` and drops the guess it replaces.
    public mutating func commit(_ text: String) {
        committed = Self.join(committed, text)
        tentative = ""
    }

    private static func join(_ first: String, _ second: String) -> String {
        let second = second.trimmingCharacters(in: .whitespacesAndNewlines)
        if first.isEmpty { return second }
        return second.isEmpty ? first : "\(first) \(second)"
    }
}

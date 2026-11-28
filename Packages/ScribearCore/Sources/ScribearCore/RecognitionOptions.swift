import Foundation

/// Parts of the speech pipeline that can be switched off to compare results.
public struct RecognitionOptions: Equatable, Sendable {
    /// Keeps quiet speech in noisy rooms, at the cost of slightly later text.
    public var noiseRobustSegmentation = true
    /// Reduces steady background noise. Off because it did not improve the
    /// word error rate in benchmark/RESULTS.md.
    public var noiseReduction = false
    /// Drops segments that Whisper most likely made up.
    public var rejectsUnlikelyText = true

    public init() {}

    public var segmentation: SpeechSegmenter.Configuration {
        noiseRobustSegmentation ? .init() : .quietRoom
    }

    /// Applies the options that change a segment's audio.
    public func prepare(_ segment: [Float]) -> [Float] {
        noiseReduction ? NoiseReducer.shared.reduceNoise(in: segment) : segment
    }

    /// Applies the options that change a segment's text.
    public func filter(_ text: String, meanLogProbability: Float) -> String {
        rejectsUnlikelyText && Self.isUnlikely(text, meanLogProbability: meanLogProbability) ? "" : text
    }

    /// Whisper's own limits: a low mean log probability, or text so repetitive
    /// that it compresses well.
    static func isUnlikely(_ text: String, meanLogProbability: Float) -> Bool {
        if meanLogProbability < -1 { return true }
        let data = Data(text.utf8)
        guard let compressed = try? (data as NSData).compressed(using: .zlib) else { return false }
        // OpenAI measures zlib streams, which add 6 bytes to this raw format.
        return Double(data.count) / Double(compressed.length + 6) > 2.4
    }
}

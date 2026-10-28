import Foundation

/// Turns a 16 kHz stream into transcript updates by decoding one segment at a
/// time. A finished segment is decoded once and committed; the open one is
/// decoded now and then for display only.
public actor StreamingTranscriber {
    public typealias Recognizer = @Sendable ([Float]) async throws -> String

    private let recognize: Recognizer
    private let previewInterval: Int
    private var segmenter: SpeechSegmenter
    private var update = TranscriptUpdate()
    private var previewedCount = 0

    /// - Parameter previewSeconds: New audio needed between two decodes of the
    ///   open segment.
    public init(
        configuration: SpeechSegmenter.Configuration = .init(),
        previewSeconds: Double = 2,
        recognize: @escaping Recognizer
    ) {
        segmenter = SpeechSegmenter(configuration: configuration)
        previewInterval = Int(previewSeconds * Double(WhisperFeatureExtractor.sampleRate))
        self.recognize = recognize
    }

    /// Feeds audio. Returns the new transcript, or nil when nothing changed.
    public func append(_ samples: [Float]) async throws -> TranscriptUpdate? {
        let before = update
        let segments = segmenter.append(samples)
        for segment in segments {
            update.commit(try await recognize(segment))
        }
        let open = segmenter.openSegment
        if !segments.isEmpty { previewedCount = 0 }
        // Skip the preview when segments just finished: decoding is behind.
        if segments.isEmpty, open.count >= previewedCount + previewInterval {
            previewedCount = open.count
            update.tentative = try await recognize(open)
        }
        return update == before ? nil : update
    }

    /// Commits the segment that was still open and returns the final text.
    public func finish() async throws -> TranscriptUpdate {
        if let segment = segmenter.finish() {
            update.commit(try await recognize(segment))
        }
        update.tentative = ""
        previewedCount = 0
        return update
    }
}

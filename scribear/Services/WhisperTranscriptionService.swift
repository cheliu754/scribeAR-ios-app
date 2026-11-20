import Foundation
import ScribearCore

@MainActor
final class WhisperTranscriptionService: LiveRecognizer {
    private var transcriber: StreamingTranscriber?
    private var onUpdate: (@MainActor (TranscriptUpdate) -> Void)?
    private var onError: (@MainActor (any Error) -> Void)?

    func start(
        onUpdate: @escaping @MainActor (TranscriptUpdate) -> Void,
        onError: @escaping @MainActor (any Error) -> Void
    ) async throws {
        let model = try await WhisperCoreAIModel.shared()
        let extractor = try WhisperFeatureExtractor()
        self.onUpdate = onUpdate
        self.onError = onError
        transcriber = StreamingTranscriber { samples in
            try await model.transcribe(features: extractor.features(from: samples))
        }
    }

    func append(_ samples: [Float]) async {
        do {
            if let update = try await transcriber?.append(samples) {
                onUpdate?(update)
            }
        } catch {
            // One segment is lost; the next one is decoded as usual.
            onError?(error)
        }
    }

    func finish() async {
        do {
            if let update = try await transcriber?.finish() {
                onUpdate?(update)
            }
        } catch {
            onError?(error)
        }
        transcriber = nil
    }
}

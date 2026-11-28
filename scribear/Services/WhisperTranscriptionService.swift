import Foundation
import ScribearCore

@MainActor
final class WhisperTranscriptionService: LiveRecognizer {
    /// Applies from the next `start`.
    var options = RecognitionOptions()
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
        transcriber = StreamingTranscriber(configuration: options.segmentation) { [options] segment in
            let result = try await model.transcribe(features: extractor.features(from: options.prepare(segment)))
            return options.filter(result.text, meanLogProbability: result.meanLogProbability)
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

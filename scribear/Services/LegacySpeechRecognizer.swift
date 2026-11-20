import AVFAudio
import ScribearCore
import Speech

/// The SFSpeechRecognizer backend the app used before SpeechAnalyzer. Kept
/// only as the baseline in benchmarks.
@MainActor
final class LegacySpeechRecognizer: LiveRecognizer {
    private let audioFormat = AVAudioFormat(
        standardFormatWithSampleRate: Double(WhisperFeatureExtractor.sampleRate), channels: 1)!
    private let speechRecognizer = SFSpeechRecognizer()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var transcript = TranscriptUpdate()
    private var onUpdate: (@MainActor (TranscriptUpdate) -> Void)?
    private var ended: AsyncStream<Void>?

    func start(
        onUpdate: @escaping @MainActor (TranscriptUpdate) -> Void,
        onError: @escaping @MainActor (any Error) -> Void
    ) async throws {
        let authorized = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
        guard authorized else { throw SpeechTranscriptionServiceError.speechPermissionDenied }
        guard let speechRecognizer, speechRecognizer.isAvailable else {
            throw SpeechTranscriptionServiceError.unavailable
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = speechRecognizer.supportsOnDeviceRecognition
        self.request = request
        self.onUpdate = onUpdate
        transcript = TranscriptUpdate()

        let (ended, end) = AsyncStream.makeStream(of: Void.self)
        self.ended = ended
        _ = speechRecognizer.recognitionTask(with: request) { [weak self] result, error in
            let text = result?.bestTranscription.formattedString
            let isFinal = result?.isFinal ?? false
            Task { @MainActor in
                if let self, let text {
                    if isFinal { self.transcript.commit(text) } else { self.transcript.tentative = text }
                    onUpdate(self.transcript)
                }
                if let error { onError(error) }
                if isFinal || error != nil { end.finish() }
            }
        }
    }

    func append(_ samples: [Float]) async {
        guard !samples.isEmpty, let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFormat, frameCapacity: AVAudioFrameCount(samples.count)
        ) else { return }
        buffer.frameLength = buffer.frameCapacity
        buffer.floatChannelData![0].update(from: samples, count: samples.count)
        request?.append(buffer)
    }

    func finish() async {
        request?.endAudio()
        if let ended { for await _ in ended {} }
        transcript.commit(transcript.tentative)
        onUpdate?(transcript)
        request = nil
        ended = nil
    }
}

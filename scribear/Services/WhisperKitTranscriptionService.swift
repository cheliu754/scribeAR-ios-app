//
//  WhisperKitTranscriptionService.swift
//  scribear
//
//  Purpose: Streams microphone audio through Argmax's WhisperKit (Core ML).
//  Connections: TranscriptionViewModel selects this service for the WhisperKit
//  model, and BenchmarkRunner benchmarks the same model variant.
//  WhisperKit owns recording, resampling, voice activity detection, feature
//  extraction, decoding, and the audio session for this path.
//

import AVFAudio
import Foundation
import WhisperKit

@MainActor
final class WhisperKitTranscriptionService {
    /// Compressed large-v3 turbo variant Argmax recommends for iOS.
    static let modelVariant = "large-v3-v20240930_626MB"

    private var pipe: WhisperKit?
    private var pipeTask: Task<WhisperKit, Error>?
    private var streamer: AudioStreamTranscriber?
    /// Identifies the running session so a start() that is still loading
    /// the model can tell it was stopped, or superseded by a newer start().
    private var currentSession: UUID?

    var isModelLoaded: Bool {
        pipe != nil
    }

    /// Downloads and specializes the model, which can take several minutes the
    /// first time.
    func prepare() async throws {
        _ = try await loadPipe()
    }

    /// Records and transcribes until `stop()` is called. `onText` receives the
    /// full session transcript each time it changes.
    func start(
        onAudioLevel: @escaping @MainActor (CGFloat) -> Void,
        onText: @escaping @MainActor (String) -> Void
    ) async throws {
        let session = UUID()
        currentSession = session

        guard await AVAudioApplication.requestRecordPermission() else {
            throw SpeechTranscriptionServiceError.microphonePermissionDenied
        }

        let pipe = try await loadPipe()
        guard currentSession == session else { return }
        guard let tokenizer = pipe.tokenizer else {
            throw WhisperKitTranscriptionError.tokenizerUnavailable
        }

        let streamer = AudioStreamTranscriber(
            audioEncoder: pipe.audioEncoder,
            featureExtractor: pipe.featureExtractor,
            segmentSeeker: pipe.segmentSeeker,
            textDecoder: pipe.textDecoder,
            tokenizer: tokenizer,
            audioProcessor: pipe.audioProcessor,
            decodingOptions: DecodingOptions(language: "en", skipSpecialTokens: true),
            stateChangeCallback: { oldState, newState in
                let level = newState.bufferEnergy.count != oldState.bufferEnergy.count
                    ? newState.bufferEnergy.last.map { CGFloat($0) }
                    : nil
                let segmentsChanged = newState.confirmedSegments != oldState.confirmedSegments
                    || newState.unconfirmedSegments != oldState.unconfirmedSegments
                let text = (newState.confirmedSegments + newState.unconfirmedSegments)
                    .map(\.text)
                    .joined()
                    .trimmingCharacters(in: .whitespacesAndNewlines)

                Task { @MainActor in
                    if let level {
                        onAudioLevel(level)
                    }
                    if segmentsChanged {
                        onText(text)
                    }
                }
            }
        )
        self.streamer = streamer

        // Returns when the stream ends: after stop(), or when WhisperKit
        // stops itself because a transcription pass failed.
        try await streamer.startStreamTranscription()

        guard currentSession == session else { return }
        currentSession = nil
        self.streamer = nil
        throw WhisperKitTranscriptionError.stoppedUnexpectedly
    }

    func stop() {
        currentSession = nil
        guard let streamer else { return }
        self.streamer = nil
        Task {
            await streamer.stopStreamTranscription()
        }
    }

    /// Loads the model once; concurrent callers share the same load.
    private func loadPipe() async throws -> WhisperKit {
        if let pipe {
            return pipe
        }

        let task = pipeTask ?? Task {
            try await WhisperKit(WhisperKitConfig(
                model: Self.modelVariant,
                verbose: false,
                prewarm: true,
                load: true
            ))
        }
        pipeTask = task

        do {
            let pipe = try await task.value
            self.pipe = pipe
            return pipe
        } catch {
            pipeTask = nil
            throw error
        }
    }
}

enum WhisperKitTranscriptionError: LocalizedError {
    case tokenizerUnavailable
    case stoppedUnexpectedly

    var errorDescription: String? {
        switch self {
        case .tokenizerUnavailable:
            "The WhisperKit tokenizer could not be loaded."
        case .stoppedUnexpectedly:
            "WhisperKit stopped transcribing unexpectedly."
        }
    }
}

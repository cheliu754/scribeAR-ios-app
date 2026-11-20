//
//  SpeechTranscriptionService.swift
//  scribear
//
//  Purpose: Streams audio to Apple's on-device SpeechAnalyzer.
//

import AVFAudio
import Foundation
import ScribearCore
import Speech

@MainActor
final class SpeechTranscriptionService: LiveRecognizer {
    private struct Session {
        let analyzer: SpeechAnalyzer
        let converter: AnalyzerInputConverter
        let input: AsyncStream<AnalyzerInput>.Continuation
        let results: Task<Void, Never>
    }

    private let audioFormat = AVAudioFormat(
        standardFormatWithSampleRate: Double(WhisperFeatureExtractor.sampleRate), channels: 1)!
    private var session: Session?
    private var transcript = TranscriptUpdate()
    private var onUpdate: (@MainActor (TranscriptUpdate) -> Void)?
    private var onError: (@MainActor (any Error) -> Void)?

    func start(
        onUpdate: @escaping @MainActor (TranscriptUpdate) -> Void,
        onError: @escaping @MainActor (any Error) -> Void
    ) async throws {
        self.onUpdate = onUpdate
        self.onError = onError
        transcript = TranscriptUpdate()
        session = try await makeSession()
    }

    func append(_ samples: [Float]) async {
        guard !samples.isEmpty else { return }
        do {
            // A failed session was dropped; carry on with a fresh one.
            if session == nil { session = try await makeSession() }
            guard let session, let buffer = AVAudioPCMBuffer(
                pcmFormat: audioFormat, frameCapacity: AVAudioFrameCount(samples.count)
            ) else { return }
            buffer.frameLength = buffer.frameCapacity
            buffer.floatChannelData![0].update(from: samples, count: samples.count)
            for input in try session.converter.convert(buffer, at: nil) {
                session.input.yield(input)
            }
        } catch {
            await fail(error)
            try? await Task.sleep(for: .seconds(1))
        }
    }

    func finish() async {
        if let session {
            do {
                for input in try session.converter.flush() {
                    session.input.yield(input)
                }
                session.input.finish()
                try await session.analyzer.finalizeAndFinishThroughEndOfInput()
                await session.results.value
            } catch {
                await fail(error)
            }
        }
        session = nil
        transcript.commit(transcript.tentative)
        onUpdate?(transcript)
    }

    private func makeSession() async throws -> Session {
        guard SpeechTranscriber.isAvailable,
              let locale = await SpeechTranscriber.supportedLocale(equivalentTo: .current) else {
            throw SpeechTranscriptionServiceError.unavailable
        }

        let transcriber = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
        if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try await request.downloadAndInstall()
        }
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            throw SpeechTranscriptionServiceError.unavailable
        }

        let (inputSequence, input) = AsyncStream.makeStream(of: AnalyzerInput.self)
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        try await analyzer.start(inputSequence: inputSequence)
        let results = Task { [weak self] in
            do {
                for try await result in transcriber.results {
                    self?.receive(String(result.text.characters), isFinal: result.isFinal)
                }
            } catch {
                // Ignore the end of a session that was already replaced.
                guard let self, session?.analyzer === analyzer else { return }
                await fail(error)
            }
        }
        return Session(
            analyzer: analyzer,
            converter: AnalyzerInputConverter(analyzerFormat: format),
            input: input,
            results: results
        )
    }

    private func receive(_ text: String, isFinal: Bool) {
        if isFinal {
            transcript.commit(text)
        } else {
            transcript.tentative = text
        }
        onUpdate?(transcript)
    }

    /// Keeps what was recognized so far and drops the session, so that the
    /// next audio starts a new one.
    private func fail(_ error: any Error) async {
        transcript.commit(transcript.tentative)
        onUpdate?(transcript)
        onError?(error)
        guard let failed = session else { return }
        session = nil
        failed.input.finish()
        await failed.analyzer.cancelAndFinishNow()
    }
}

enum SpeechTranscriptionServiceError: LocalizedError {
    case unavailable
    case speechPermissionDenied
    case microphonePermissionDenied
    case audioSessionActivationFailed

    var errorDescription: String? {
        switch self {
        case .unavailable:
            "Speech recognition is currently unavailable."
        case .speechPermissionDenied:
            "Speech recognition permission was denied."
        case .microphonePermissionDenied:
            "Microphone permission was denied."
        case .audioSessionActivationFailed:
            "The audio session could not be activated."
        }
    }
}

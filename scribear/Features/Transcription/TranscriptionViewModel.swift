//
//  TranscriptionViewModel.swift
//  scribear
//
//  Purpose: Coordinates recording, live transcription, and waveform state.
//

import Foundation
import Observation
import ScribearCore
import UIKit

@MainActor
@Observable
final class TranscriptionViewModel {
    private let microphone = MicrophoneCapture()
    private let speechService = SpeechTranscriptionService()
    private let whisperService = WhisperTranscriptionService()
    private let whisperKitService = WhisperKitTranscriptionService()
    /// The last recording's work. Each recording waits for the one before it,
    /// so an old session cannot be torn down on top of a new one.
    private var session: Task<Void, Never>?
    private var recordingID: UUID?

    var currentTranscript: Transcript?
    var audioLevels: [CGFloat] = []
    var inputGain = 1.0
    var selectedModel: TranscriptionModel = .appleSpeech
    var recognitionOptions = RecognitionOptions()
    var errorMessage: String?
    var statusMessage: String?

    var isRecording: Bool { recordingID != nil }

    func startRecording() {
        guard !isRecording else { return }

        let id = UUID()
        recordingID = id
        errorMessage = nil
        statusMessage = nil
        audioLevels = []
        UIApplication.shared.isIdleTimerDisabled = true

        switch selectedModel {
        case .appleSpeech:
            enqueue { await self.record(id: id, with: self.speechService) }
        case .whisperLargeV3FP16:
            let options = recognitionOptions
            enqueue {
                self.whisperService.options = options
                await self.record(id: id, with: self.whisperService)
            }
        case .whisperKitLargeV3Turbo:
            if !whisperKitService.isModelLoaded {
                statusMessage = "Preparing the WhisperKit model. The first run downloads about 626 MB and can take several minutes."
            }
            // Not queued, so that a recording with another model does not have
            // to wait for this download.
            Task {
                do {
                    try await whisperKitService.prepare()
                    enqueue { await self.recordWithWhisperKit(id: id) }
                } catch {
                    fail(error, id: id)
                }
            }
        }
    }

    private func enqueue(_ work: @escaping @MainActor () async -> Void) {
        let previous = session
        session = Task {
            await previous?.value
            await work()
        }
    }

    func setInputGain(_ gain: Double) {
        inputGain = min(4.0, max(1.0, gain))
        microphone.setDisplayGain(Float(inputGain))
    }

    /// Stops listening. Text for audio already heard may still arrive.
    func stopRecording() {
        recordingID = nil
        whisperKitService.stop()
        statusMessage = nil
        audioLevels = []
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func record(id: UUID, with recognizer: any LiveRecognizer) async {
        guard recordingID == id else { return }
        let prefix = beginTranscript()
        let ingest = SpeechAudioIngest()
        do {
            try await recognizer.start(
                onUpdate: { [weak self] update in
                    guard let self else { return }
                    // Recognition works again after a temporary error.
                    if recordingID == id { errorMessage = nil }
                    show(update.text, after: prefix)
                },
                onError: { [weak self] error in
                    self?.errorMessage = error.localizedDescription
                }
            )
            if recordingID == id {
                try await microphone.start(
                    into: ingest,
                    onAudioLevel: { [weak self] level in self?.show(level, id: id) },
                    onFailure: { [weak self] error in
                        self?.fail(error, id: id)
                    }
                )
            }
        } catch {
            fail(error, id: id)
        }

        while recordingID == id {
            try? await Task.sleep(for: .milliseconds(100))
            await recognizer.append(ingest.drain())
        }
        await microphone.stop()
        if let rest = try? ingest.finish() {
            await recognizer.append(rest)
        }
        await recognizer.finish()
    }

    /// WhisperKit records by itself and returns when the recording ends.
    private func recordWithWhisperKit(id: UUID) async {
        guard recordingID == id else { return }
        let prefix = beginTranscript()
        do {
            try await whisperKitService.start(
                onAudioLevel: { [weak self] level in self?.show(level, id: id) },
                onText: { [weak self] text in self?.show(text, after: prefix) }
            )
        } catch {
            fail(error, id: id)
        }
    }

    /// Returns the text that the new recording's text goes after.
    private func beginTranscript() -> String {
        if currentTranscript == nil {
            currentTranscript = Transcript(title: "New transcription", text: "")
        }
        return currentTranscript?.text.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }

    private func show(_ text: String, after prefix: String) {
        currentTranscript?.text = [prefix, text].filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    private func show(_ level: CGFloat, id: UUID) {
        guard recordingID == id else { return }
        statusMessage = nil
        audioLevels.append(level)
        if audioLevels.count > 72 {
            audioLevels.removeFirst(audioLevels.count - 72)
        }
    }

    private func fail(_ error: any Error, id: UUID) {
        guard recordingID == id else { return }
        stopRecording()
        errorMessage = error.localizedDescription
    }
}

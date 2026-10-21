//
//  TranscriptionViewModel.swift
//  scribear
//
//  Purpose: Coordinates recording, live transcription, and waveform state.
//

import Foundation
import Observation

@MainActor
@Observable
final class TranscriptionViewModel {
    private let speechService = SpeechTranscriptionService()
    private let whisperService = WhisperTranscriptionService()
    private let whisperKitService = WhisperKitTranscriptionService()
    private var activeModel: TranscriptionModel?
    private var sessionPrefix = ""
    private var lastRecognitionText = ""
    private var sessionText = ""

    var currentTranscript: Transcript?
    var isRecording = false
    var audioLevels: [CGFloat] = []
    var inputGain = 1.0
    var selectedModel: TranscriptionModel = .appleSpeech
    var errorMessage: String?
    var statusMessage: String?

    func startRecording() {
        guard !isRecording else { return }

        let model = selectedModel
        activeModel = model
        errorMessage = nil
        statusMessage = nil
        isRecording = true
        sessionPrefix = currentTranscript?.text.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        lastRecognitionText = ""
        sessionText = ""
        if currentTranscript == nil {
            currentTranscript = Transcript(title: "New transcription", text: "")
        }
        audioLevels = []

        if model == .whisperKitLargeV3Turbo && !whisperKitService.isModelLoaded {
            statusMessage = "Preparing the WhisperKit model. The first run downloads about 626 MB and can take several minutes."
        }

        let onAudioLevel: @MainActor (CGFloat) -> Void = { [weak self] level in
            guard let self else { return }
            self.statusMessage = nil
            self.audioLevels.append(level)
            if self.audioLevels.count > 72 {
                self.audioLevels.removeFirst(self.audioLevels.count - 72)
            }
        }

        Task {
            do {
                switch model {
                case .appleSpeech:
                    try await speechService.start(
                        onAudioLevel: onAudioLevel,
                        onText: { [weak self] text in self?.appendRecognition(text) }
                    )
                case .whisperLargeV3FP16:
                    try await whisperService.start(
                        onAudioLevel: onAudioLevel,
                        onText: { [weak self] text in self?.appendRecognition(text) }
                    )
                case .whisperKitLargeV3Turbo:
                    // Runs until stopRecording() ends the stream.
                    try await whisperKitService.start(
                        onAudioLevel: onAudioLevel,
                        onText: { [weak self] text in self?.replaceSessionText(with: text) }
                    )
                }
            } catch {
                isRecording = false
                activeModel = nil
                statusMessage = nil
                errorMessage = error.localizedDescription
                audioLevels = []
            }
        }
    }

    func setInputGain(_ gain: Double) {
        inputGain = min(4.0, max(1.0, gain))
        speechService.setInputGain(Float(inputGain))
        whisperService.setInputGain(Float(inputGain))
    }

    func stopRecording() {
        guard isRecording else { return }

        switch activeModel {
        case .appleSpeech:
            speechService.stop()
        case .whisperLargeV3FP16:
            whisperService.stop()
        case .whisperKitLargeV3Turbo:
            whisperKitService.stop()
        case nil:
            break
        }
        activeModel = nil
        isRecording = false
        statusMessage = nil
        audioLevels = []
    }

    /// For backends that report recognition text which may restart or repeat;
    /// only the part not already seen is appended to the session.
    private func appendRecognition(_ text: String) {
        let recognitionText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !recognitionText.isEmpty else { return }

        let newText: String
        if recognitionText.hasPrefix(lastRecognitionText) {
            newText = String(recognitionText.dropFirst(lastRecognitionText.count))
        } else {
            newText = recognitionText
        }

        lastRecognitionText = recognitionText
        let trimmedNewText = newText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedNewText.isEmpty else { return }

        replaceSessionText(
            with: sessionText.isEmpty ? trimmedNewText : "\(sessionText) \(trimmedNewText)"
        )
    }

    /// For backends that report the full session transcript on every update.
    private func replaceSessionText(with text: String) {
        sessionText = text
        currentTranscript?.text = sessionPrefix.isEmpty
            ? sessionText
            : "\(sessionPrefix)\n\n\(sessionText)"
    }
}

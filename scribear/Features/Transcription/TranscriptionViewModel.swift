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
    private var sessionPrefix = ""
    private var lastRecognitionText = ""
    private var sessionText = ""

    var currentTranscript: Transcript?
    var isRecording = false
    var audioLevels: [CGFloat] = []
    var errorMessage: String?

    func startRecording() {
        guard !isRecording else { return }

        errorMessage = nil
        isRecording = true
        sessionPrefix = currentTranscript?.text.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        lastRecognitionText = ""
        sessionText = ""
        if currentTranscript == nil {
            currentTranscript = Transcript(title: "New transcription", text: "")
        }
        audioLevels = []

        Task {
            do {
                try await speechService.start(
                    onAudioLevel: { [weak self] level in
                        guard let self else { return }
                        self.audioLevels.append(level)
                        if self.audioLevels.count > 72 {
                            self.audioLevels.removeFirst(self.audioLevels.count - 72)
                        }
                    },
                    onText: { [weak self] text in
                        guard let self else { return }
                        let recognitionText = text.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !recognitionText.isEmpty else { return }

                        let newText: String
                        if recognitionText.hasPrefix(self.lastRecognitionText) {
                            newText = String(recognitionText.dropFirst(self.lastRecognitionText.count))
                        } else {
                            newText = recognitionText
                        }

                        self.lastRecognitionText = recognitionText
                        let trimmedNewText = newText.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmedNewText.isEmpty else { return }

                        self.sessionText = self.sessionText.isEmpty
                            ? trimmedNewText
                            : "\(self.sessionText) \(trimmedNewText)"
                        self.currentTranscript?.text = self.sessionPrefix.isEmpty
                            ? self.sessionText
                            : "\(self.sessionPrefix)\n\n\(self.sessionText)"
                    }
                )
            } catch {
                isRecording = false
                errorMessage = error.localizedDescription
                audioLevels = []
            }
        }
    }

    func stopRecording() {
        guard isRecording else { return }

        speechService.stop()
        isRecording = false
        audioLevels = []
    }
}

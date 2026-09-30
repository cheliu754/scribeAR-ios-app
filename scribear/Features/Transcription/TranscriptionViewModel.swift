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

    var currentTranscript: Transcript?
    var isRecording = false
    var audioLevels: [CGFloat] = []
    var errorMessage: String?

    func startRecording() {
        guard !isRecording else { return }

        errorMessage = nil
        isRecording = true
        sessionPrefix = currentTranscript?.text.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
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
                        let sessionText = text.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !sessionText.isEmpty else { return }

                        self.currentTranscript?.text = self.sessionPrefix.isEmpty
                            ? sessionText
                            : "\\(self.sessionPrefix)\\n\\n\\(sessionText)"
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

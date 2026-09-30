//
//  TranscriptionViewModel.swift
//  scribear
//
//  Purpose: Coordinates recording/transcription state for the transcription UI.
//  Connections: This layer will call SpeechTranscriptionService for audio,
//  FoundationModelsService for optional cleanup, and publish Transcript values
//  to TranscriptionView without putting service logic in the view.
//

import Foundation
import Observation

@MainActor
@Observable
final class TranscriptionViewModel {
    private let speechService = SpeechTranscriptionService()
    var currentTranscript: Transcript?
    var isRecording = false
    var audioLevels: [CGFloat] = []

    func startRecording() {
        wireUpMicrophone()
        isRecording = true
    }

    // TODO: Replace this placeholder with the microphone audio pipeline.
    // This function should request permission, configure AVAudioSession,
    // start an audio engine/tap, and convert incoming audio buffers into
    // normalized levels for audioLevels and speech transcription.
    private func wireUpMicrophone() {
        // TODO: Implement microphone permission and audio streaming.
    }

    func stopRecording() {
        // Stop the recorder and clear live levels after the final transcript
        // has been passed to speechService.
        isRecording = false
        audioLevels = []
    }
}

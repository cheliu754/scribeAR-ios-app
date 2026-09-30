//
//  SpeechTranscriptionService.swift
//  scribear
//
//  Purpose: Owns speech-to-text work using Apple's Speech framework.
//  Connections: The Transcription feature will pass microphone or audio-file
//  input here; this service returns text that can become a Transcript. It is
//  intentionally a skeleton until recording and authorization are added.
//

import Foundation
import Speech

final class SpeechTranscriptionService {
    func transcribeAudioFile(at url: URL) async throws -> String {
        // Add SFSpeechRecognizer authorization and recognition-request logic here.
        // Keep Speech framework details out of SwiftUI views and view models.
        throw SpeechTranscriptionServiceError.notImplemented
    }
}

enum SpeechTranscriptionServiceError: LocalizedError {
    case notImplemented

    var errorDescription: String? {
        "Speech transcription has not been implemented yet."
    }
}

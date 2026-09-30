//
//  FoundationModelsService.swift
//  scribear
//
//  Purpose: Provides app-specific language tasks such as summarizing or
//  cleaning up a Transcript with Apple's Foundation Models framework.
//  Connections: TranscriptionViewModel can call this service after speech
//  recognition completes. The existing FoundationModelsExample.swift remains
//  as a standalone test; this file is the production-facing service boundary.
//

import Foundation
import FoundationModels

@available(iOS 26.0, *)
final class FoundationModelsService {
    private let model = SystemLanguageModel.default

    func summarize(_ text: String) async throws -> String {
        guard case .available = model.availability else {
            throw FoundationModelsServiceError.modelUnavailable
        }

        let session = LanguageModelSession(
            instructions: "You summarize transcriptions clearly and briefly."
        )

        let response = try await session.respond(
            to: "Summarize this transcription in three concise bullet points:\n\n\(text)"
        )

        return response.content
    }
}

enum FoundationModelsServiceError: LocalizedError {
    case modelUnavailable

    var errorDescription: String? {
        "The on-device Foundation Model is unavailable."
    }
}

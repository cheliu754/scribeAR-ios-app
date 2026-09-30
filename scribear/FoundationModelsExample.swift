//
//  FoundationModelsExample.swift
//  scribear
//
//  Purpose: Keeps a small standalone Foundation Models smoke test in the app.
//  Connections: This file is intentionally independent from the production
//  FoundationModelsService so it can remain a learning/reference example.
//

import Foundation
import FoundationModels

/// Small, isolated example of calling Apple's on-device Foundation Model.
@available(iOS 26.0, *)
enum FoundationModelsExample {
    private static let model = SystemLanguageModel.default

    static var availability: SystemLanguageModel.Availability {
        model.availability
    }

    /// Sends one prompt to the on-device model and returns its text response.
    static func runTestPrompt() async -> Result<String, Error> {
        guard case .available = model.availability else {
            return .failure(FoundationModelsExampleError.modelUnavailable)
        }

        do {
            let session = LanguageModelSession(
                instructions: "You are a concise assistant for a transcription app."
            )

            let response = try await session.respond(
                to: "In one sentence, explain why transcriptions are useful."
            )

            return .success(response.content)
        } catch {
            return .failure(error)
        }
    }
}

enum FoundationModelsExampleError: LocalizedError {
    case modelUnavailable

    var errorDescription: String? {
        "Apple Intelligence is not available on this device or is still preparing."
    }
}

//
//  Transcript.swift
//  scribear
//
//  Purpose: Defines the app's domain model for a completed transcription.
//  Connections: SpeechTranscriptionService produces transcript text, this model
//  carries it through the History and Transcription features, and a future
//  persistence layer can encode/decode it for chat history.
//

import Foundation

struct Transcript: Codable, Hashable, Identifiable, Sendable {
    let id: UUID
    var title: String
    var text: String
    var createdAt: Date

    init(
        id: UUID = UUID(),
        title: String,
        text: String,
        createdAt: Date = .now
    ) {
        self.id = id
        self.title = title
        self.text = text
        self.createdAt = createdAt
    }
}

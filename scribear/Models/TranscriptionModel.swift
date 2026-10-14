import Foundation

enum TranscriptionModel: String, CaseIterable, Identifiable, Sendable {
    case appleSpeech
    case whisperLargeV3FP16

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .appleSpeech:
            return "Apple Speech"
        case .whisperLargeV3FP16:
            return "Whisper large-v3 · FP16"
        }
    }

    var requiresCoreAI: Bool {
        self == .whisperLargeV3FP16
    }
}

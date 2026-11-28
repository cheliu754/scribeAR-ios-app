import Foundation

enum TranscriptionModel: String, CaseIterable, Identifiable, Sendable {
    case appleSpeech
    case whisperCoreAI
    case whisperKitLargeV3Turbo

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .appleSpeech:
            return "Apple Speech"
        case .whisperCoreAI:
            return "Whisper large-v3 turbo · Core AI"
        case .whisperKitLargeV3Turbo:
            return "Whisper large-v3 turbo · WhisperKit"
        }
    }

    var requiresCoreAI: Bool {
        self == .whisperCoreAI
    }

    /// Only this backend runs the app's own segmentation and Whisper front end.
    var supportsRecognitionOptions: Bool {
        self == .whisperCoreAI
    }

    /// WhisperKit captures the microphone itself, so the app's input gain
    /// stage is not in its audio path.
    var supportsInputGain: Bool {
        self != .whisperKitLargeV3Turbo
    }
}

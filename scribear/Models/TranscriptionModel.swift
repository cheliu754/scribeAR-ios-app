import Foundation

enum TranscriptionModel: String, CaseIterable, Identifiable, Sendable {
    case appleSpeech
    case whisperLargeV3FP16
    case whisperKitLargeV3Turbo

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .appleSpeech:
            return "Apple Speech"
        case .whisperLargeV3FP16:
            return "Whisper large-v3 · Core AI FP16"
        case .whisperKitLargeV3Turbo:
            return "Whisper large-v3 turbo · WhisperKit"
        }
    }

    var requiresCoreAI: Bool {
        self == .whisperLargeV3FP16
    }

    /// Only this backend runs the app's own segmentation and Whisper front end.
    var supportsRecognitionOptions: Bool {
        self == .whisperLargeV3FP16
    }

    /// WhisperKit captures the microphone itself, so the app's input gain
    /// stage is not in its audio path.
    var supportsInputGain: Bool {
        self != .whisperKitLargeV3Turbo
    }
}

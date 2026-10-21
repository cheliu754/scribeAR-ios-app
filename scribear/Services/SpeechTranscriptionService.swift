//
//  SpeechTranscriptionService.swift
//  scribear
//
//  Purpose: Captures microphone audio and streams it to Apple's Speech framework.
//

import AVFAudio
import Foundation
import Speech

@MainActor
final class SpeechTranscriptionService {
    private let audioEngine = AVAudioEngine()
    private let audioSessionController = AudioSessionController()
    private let audioGain = AudioGainBox(value: 1.0)
    private let speechRecognizer = SFSpeechRecognizer()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?

    func start(
        onAudioLevel: @escaping @MainActor (CGFloat) -> Void,
        onText: @escaping @MainActor (String) -> Void
    ) async throws {
        try await requestPermissions()

        guard let speechRecognizer, speechRecognizer.isAvailable else {
            throw SpeechTranscriptionServiceError.unavailable
        }

        stop()
        try await audioSessionController.activate()

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if speechRecognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        recognitionRequest = request

        recognitionTask = speechRecognizer.recognitionTask(with: request) { result, error in
            if let result {
                Task { @MainActor in
                    onText(result.bestTranscription.formattedString)
                }
            }

            if error != nil {
                Task { @MainActor in
                    onText("")
                }
            }
        }

        let inputNode = audioEngine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)

        inputNode.installTap(
            onBus: 0,
            bufferSize: 1_024,
            format: recordingFormat
        ) { [audioGain] buffer, _ in
            Self.applyGain(audioGain.value, to: buffer)
            request.append(buffer)
            let level = Self.rmsLevel(for: buffer)

            Task { @MainActor in
                onAudioLevel(level)
            }
        }

        audioEngine.prepare()
        do {
            try audioEngine.start()
        } catch {
            inputNode.removeTap(onBus: 0)
            recognitionTask?.cancel()
            recognitionTask = nil
            recognitionRequest = nil
            throw error
        }
    }

    func setInputGain(_ gain: Float) {
        audioGain.value = min(4.0, max(1.0, gain))
    }

    func stop() {
        if audioEngine.isRunning {
            audioEngine.stop()
        }

        audioEngine.inputNode.removeTap(onBus: 0)
        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
        Task {
            await audioSessionController.deactivate()
        }
    }

    private func requestPermissions() async throws {
        let speechAuthorized = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status == .authorized)
            }
        }

        guard speechAuthorized else {
            throw SpeechTranscriptionServiceError.speechPermissionDenied
        }

        let microphoneAuthorized = await AVAudioApplication.requestRecordPermission()
        guard microphoneAuthorized else {
            throw SpeechTranscriptionServiceError.microphonePermissionDenied
        }
    }

    private static func applyGain(_ gain: Float, to buffer: AVAudioPCMBuffer) {
        let frameCount = Int(buffer.frameLength)
        let channelCount = Int(buffer.format.channelCount)

        guard frameCount > 0, channelCount > 0,
              let channelData = buffer.floatChannelData else {
            return
        }

        for channel in 0..<channelCount {
            for frame in 0..<frameCount {
                channelData[channel][frame] = min(1.0, max(-1.0, channelData[channel][frame] * gain))
            }
        }
    }

    private static func rmsLevel(for buffer: AVAudioPCMBuffer) -> CGFloat {
        guard let channelData = buffer.floatChannelData?[0] else {
            return 0.04
        }

        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else {
            return 0.04
        }

        var sum: Float = 0
        for index in 0..<frameCount {
            let sample = channelData[index]
            sum += sample * sample
        }

        let rms = sqrt(sum / Float(frameCount))
        let normalized = min(1.0, max(0.04, CGFloat((20.0 * log10(max(rms, 0.000_01)) + 60.0) / 60.0)))
        return normalized
    }
}

private final class AudioGainBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storedValue: Float

    init(value: Float) {
        storedValue = value
    }

    var value: Float {
        get {
            lock.lock()
            defer { lock.unlock() }
            return storedValue
        }
        set {
            lock.lock()
            storedValue = newValue
            lock.unlock()
        }
    }
}

enum SpeechTranscriptionServiceError: LocalizedError {
    case unavailable
    case speechPermissionDenied
    case microphonePermissionDenied
    case audioSessionActivationFailed

    var errorDescription: String? {
        switch self {
        case .unavailable:
            "Speech recognition is currently unavailable."
        case .speechPermissionDenied:
            "Speech recognition permission was denied."
        case .microphonePermissionDenied:
            "Microphone permission was denied."
        case .audioSessionActivationFailed:
            "The audio session could not be activated."
        }
    }
}

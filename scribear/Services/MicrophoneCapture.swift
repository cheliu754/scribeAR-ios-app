import AVFAudio
import ScribearCore

/// Owns the audio engine and session while recording, and keeps capture going
/// across interruptions and route changes.
@MainActor
final class MicrophoneCapture {
    private let audioEngine = AVAudioEngine()
    private let audioSessionController = AudioSessionController()
    private let meter = AudioLevelMeter()
    private var observers: [Task<Void, Never>] = []

    func setDisplayGain(_ gain: Float) {
        meter.gain = min(4, max(1, gain))
    }

    /// - Parameter onFailure: Capture stopped and could not be restarted.
    func start(
        into ingest: SpeechAudioIngest,
        onAudioLevel: @escaping @MainActor (CGFloat) -> Void,
        onFailure: @escaping @MainActor (any Error) -> Void
    ) async throws {
        guard await AVAudioApplication.requestRecordPermission() else {
            throw SpeechTranscriptionServiceError.microphonePermissionDenied
        }

        try await audioSessionController.activate()
        let tap = Self.makeTap(ingest: ingest, meter: meter, onAudioLevel: onAudioLevel)
        do {
            try startEngine(tap: tap)
        } catch {
            await stop()
            throw error
        }

        let restart = { [weak self] in
            guard let self else { return }
            do {
                try await audioSessionController.activate()
                try startEngine(tap: tap)
            } catch {
                onFailure(error)
            }
        }
        // The engine stops itself when the input's format changes, for example
        // when a headset connects.
        observers = [
            Task {
                for await _ in NotificationCenter.default.notifications(
                    named: .AVAudioEngineConfigurationChange, object: audioEngine
                ).map({ _ in }) {
                    await restart()
                }
            },
            Task {
                for await type in NotificationCenter.default.notifications(
                    named: AVAudioSession.interruptionNotification
                ).map({ $0.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt }) {
                    if type == AVAudioSession.InterruptionType.ended.rawValue {
                        await restart()
                    }
                }
            }
        ]
    }

    func stop() async {
        observers.forEach { $0.cancel() }
        observers = []
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        await audioSessionController.deactivate()
    }

    private func startEngine(tap: @escaping AVAudioNodeTapBlock) throws {
        let inputNode = audioEngine.inputNode
        inputNode.removeTap(onBus: 0)
        let format = inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw SpeechResamplerError.unsupportedFormat
        }
        inputNode.installTap(onBus: 0, bufferSize: 1_024, format: format, block: tap)
        audioEngine.prepare()
        try audioEngine.start()
    }

    /// Built outside the main actor because it runs on the audio thread.
    nonisolated private static func makeTap(
        ingest: SpeechAudioIngest,
        meter: AudioLevelMeter,
        onAudioLevel: @escaping @MainActor (CGFloat) -> Void
    ) -> AVAudioNodeTapBlock {
        { buffer, _ in
            // A buffer that cannot be converted is dropped; the next may be fine.
            try? ingest.append(buffer)
            let level = CGFloat(meter.level(of: buffer))
            Task { @MainActor in
                onAudioLevel(level)
            }
        }
    }
}

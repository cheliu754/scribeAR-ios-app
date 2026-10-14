import AVFAudio
import Foundation

@MainActor
final class WhisperTranscriptionService {
    private let audioEngine = AVAudioEngine()
    private let audioSessionController = AudioSessionController()
    private let samples = AudioSampleBuffer()
    private var loadedModel: WhisperCoreAIModel?
    private var transcriptionTask: Task<Void, Never>?
    private var audioGain: Float = 1

    func setInputGain(_ gain: Float) {
        audioGain = min(4, max(1, gain))
    }

    func start(
        onAudioLevel: @escaping @MainActor (CGFloat) -> Void,
        onText: @escaping @MainActor (String) -> Void
    ) async throws {
        try await audioSessionController.activate()

        let inputNode = audioEngine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(domain: "WhisperAudio", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "The microphone did not provide a valid PCM format."
            ])
        }

        samples.removeAll()
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1_024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let mono = self.monoSamples(from: buffer)
            let gain = self.audioGain
            let amplified = mono.map { max(-1, min(1, $0 * gain)) }
            self.samples.append(amplified)

            let rms = amplified.reduce(into: Float.zero) { $0 += $1 * $1 }
            let level = CGFloat(min(1, sqrt(rms / Float(max(1, amplified.count))) * 4))
            Task { @MainActor in
                onAudioLevel(level)
            }
        }

        audioEngine.prepare()
        try audioEngine.start()

        transcriptionTask?.cancel()
        transcriptionTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(3))
                guard !Task.isCancelled else { return }
                let snapshot = self.samples.snapshot()
                guard snapshot.count >= 16_000 else { continue }

                do {
                    let text = try await self.transcribe(snapshot)
                    guard !text.isEmpty else { continue }
                    await onText(text)
                } catch {
                    // A transient decode failure should not tear down the microphone.
                }
            }
        }
    }

    func stop() {
        transcriptionTask?.cancel()
        transcriptionTask = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        samples.removeAll()
        Task {
            await audioSessionController.deactivate()
        }
    }

    private func transcribe(_ samples: [Float]) async throws -> String {
        let features = WhisperAudioPreprocessor().makeInput(from: samples)
        #if canImport(CoreAI)
        if #available(iOS 27.0, *) {
            if loadedModel == nil {
                loadedModel = try await WhisperCoreAIModel()
            }
            guard let loadedModel else {
                throw WhisperCoreAIError.invalidModel
            }
            return try await loadedModel.transcribe(features: features)
        } else {
            throw WhisperCoreAIError.unsupportedOS
        }
        #else
        throw WhisperCoreAIError.unsupportedOS
        #endif
    }

    private func monoSamples(from buffer: AVAudioPCMBuffer) -> [Float] {
        guard let channelData = buffer.floatChannelData else { return [] }
        let frameCount = Int(buffer.frameLength)
        let channelCount = Int(buffer.format.channelCount)
        guard channelCount > 0 else { return [] }

        if channelCount == 1 {
            return Array(UnsafeBufferPointer(start: channelData[0], count: frameCount))
        }

        return (0..<frameCount).map { frame in
            var value: Float = 0
            for channel in 0..<channelCount {
                value += channelData[channel][frame]
            }
            return value / Float(channelCount)
        }
    }

}

private final class AudioSampleBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Float] = []

    func append(_ newValues: [Float]) {
        lock.lock()
        values.append(contentsOf: newValues)
        let maximum = WhisperAudioPreprocessor.sampleCount * 2
        if values.count > maximum {
            values.removeFirst(values.count - maximum)
        }
        lock.unlock()
    }

    func snapshot() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        return values
    }

    func removeAll() {
        lock.lock()
        values.removeAll(keepingCapacity: true)
        lock.unlock()
    }
}

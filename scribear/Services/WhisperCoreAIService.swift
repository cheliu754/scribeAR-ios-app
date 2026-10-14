import Accelerate
import Foundation

#if canImport(CoreAI)
import CoreAI
#endif

enum WhisperCoreAIError: LocalizedError {
    case unsupportedOS
    case modelNotBundled
    case invalidModel
    case missingOutput
    case unsupportedModelShape

    var errorDescription: String? {
        switch self {
        case .unsupportedOS:
            return "Whisper large-v3 requires iOS 27 or later."
        case .modelNotBundled:
            return "The Whisper large-v3 FP16 model is not bundled. Add whisper-large-v3_float16.aimodel to the app target."
        case .invalidModel:
            return "The bundled Whisper model is invalid."
        case .missingOutput:
            return "Whisper did not return logits."
        case .unsupportedModelShape:
            return "The Whisper model has an unsupported input or output shape."
        }
    }
}

struct WhisperAudioPreprocessor: Sendable {
    static let sampleRate = 16_000
    static let sampleCount = 480_000
    static let featureCount = 128
    static let frameCount = 3_000

    func makeInput(from samples: [Float]) -> [Float] {
        var padded = Array(samples.suffix(Self.sampleCount))
        if padded.count < Self.sampleCount {
            padded.append(contentsOf: repeatElement(0, count: Self.sampleCount - padded.count))
        }

        let frameLength = 400
        let hopLength = 160
        let frequencyBinCount = frameLength / 2 + 1
        let melFilters = Self.makeMelFilters(
            filterCount: Self.featureCount,
            frequencyBinCount: frequencyBinCount,
            sampleRate: Self.sampleRate
        )
        var mel = Array(repeating: Float.zero, count: Self.featureCount * Self.frameCount)
        var window = Array(repeating: Float.zero, count: frameLength)
        var imaginary = Array(repeating: Float.zero, count: frameLength)
        var realOutput = Array(repeating: Float.zero, count: frameLength)
        var imaginaryOutput = Array(repeating: Float.zero, count: frameLength)
        let setup = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(frameLength), .FORWARD)

        defer {
            if let setup {
                vDSP_DFT_DestroySetup(setup)
            }
        }

        for frame in 0..<Self.frameCount {
            let start = frame * hopLength
            for index in 0..<frameLength {
                let sourceIndex = start + index
                let sample = sourceIndex < padded.count ? padded[sourceIndex] : 0
                let phase = Float(index) / Float(frameLength - 1)
                window[index] = sample * (0.5 - 0.5 * cos(2 * .pi * phase))
            }

            guard let setup else { continue }
            vDSP_DFT_Execute(
                setup,
                window,
                imaginary,
                &realOutput,
                &imaginaryOutput
            )

            for band in 0..<Self.featureCount {
                var energy: Float = 0
                for bin in 0..<frequencyBinCount {
                    let filterValue = melFilters[band][bin]
                    guard filterValue > 0 else { continue }
                    let power = realOutput[bin] * realOutput[bin]
                        + imaginaryOutput[bin] * imaginaryOutput[bin]
                    energy += power * filterValue
                }
                mel[band * Self.frameCount + frame] = log10(max(energy, 1e-10))
            }
        }

        let peak = mel.max() ?? 0
        return mel.map { (max($0, peak - 8) + 4) / 4 }
    }

    private static func makeMelFilters(
        filterCount: Int,
        frequencyBinCount: Int,
        sampleRate: Int
    ) -> [[Float]] {
        func mel(_ frequency: Float) -> Float {
            1127 * log(1 + frequency / 700)
        }

        func frequency(_ mel: Float) -> Float {
            700 * (exp(mel / 1127) - 1)
        }

        let lowMel = mel(0)
        let highMel = mel(Float(sampleRate) / 2)
        let points = (0...(filterCount + 1)).map { index in
            frequency(lowMel + (highMel - lowMel) * Float(index) / Float(filterCount + 1))
        }
        let binFrequencies = (0..<frequencyBinCount).map {
            Float($0 * 2 * (sampleRate / 2)) / Float((frequencyBinCount - 1) * 2)
        }

        return (0..<filterCount).map { filter in
            let left = points[filter]
            let center = points[filter + 1]
            let right = points[filter + 2]

            return binFrequencies.map { value in
                if value < left || value > right { return 0 }
                if value <= center { return (value - left) / max(center - left, 1e-6) }
                return (right - value) / max(right - center, 1e-6)
            }
        }
    }
}

#if canImport(CoreAI)

@available(iOS 27.0, *)
actor WhisperCoreAIModel {
    private let function: InferenceFunction

    init(bundle: Bundle = .main) async throws {
        guard let modelURL = bundle.url(
            forResource: "whisper-large-v3_float16",
            withExtension: "aimodel"
        ) else {
            throw WhisperCoreAIError.modelNotBundled
        }

        // Prefer the GPU delegate for this exported asset. Its CPU/ANE
        // specialization is unavailable on the target iPad architecture.
        let options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        let model = try await AIModel(contentsOf: modelURL, options: options)
        guard let loadedFunction = try model.loadFunction(named: "main") else {
            throw WhisperCoreAIError.invalidModel
        }
        function = loadedFunction
    }

    func transcribe(features: [Float], maxTokens: Int = 96) async throws -> String {
        guard features.count == WhisperAudioPreprocessor.featureCount * WhisperAudioPreprocessor.frameCount else {
            throw WhisperCoreAIError.unsupportedModelShape
        }

        var featureArray = await NDArray(
            shape: [1, WhisperAudioPreprocessor.featureCount, WhisperAudioPreprocessor.frameCount],
            scalarType: .float16
        )
        var featureRawView = featureArray.mutableRawView()
        var featureBytes = featureRawView.mutableBytes
        for index in features.indices {
            let bits = Float16(features[index]).bitPattern
            featureBytes.storeBytes(of: bits, toByteOffset: index * 2, as: UInt16.self)
        }

        // Whisper decoder prompt: start-of-transcript, English, transcribe,
        // and no-timestamps.  50360 is <|startoflm|> and 50364 is the first
        // timestamp token; using either here puts the decoder in the wrong
        // generation mode.
        let startOfTranscript: Int32 = 50258
        let english: Int32 = 50259
        let transcribeTask: Int32 = 50359
        let noTimestamps: Int32 = 50363
        let endOfText: Int32 = 50257
        var decoderTokens: [Int32] = [
            startOfTranscript,
            english,
            transcribeTask,
            noTimestamps
        ]

        for _ in 0..<maxTokens {
            let decoderInput = NDArray(
                scalars: decoderTokens,
                shape: [1, decoderTokens.count]
            )
            var outputs = try await function.run(inputs: [
                "input_features": featureArray,
                "decoder_input_ids": decoderInput
            ])
            guard let logitsValue = outputs.remove("logits"),
                  let logits = logitsValue.ndArray else {
                throw WhisperCoreAIError.missingOutput
            }

            let logitsRawView = logits.rawView()
            let valueCount = logits.shape.reduce(1, *)
            guard valueCount > 0 else {
                throw WhisperCoreAIError.missingOutput
            }

            let vocabularySize = valueCount / decoderTokens.count
            guard vocabularySize > 0 else {
                throw WhisperCoreAIError.unsupportedModelShape
            }

            let lastRowStart = valueCount - vocabularySize
            var bestToken = 0
            var bestValue = -Float.infinity
            for index in 0..<vocabularySize {
                let value = logitsRawView.withUnsafeBytes { pointer, _, _ in
                    let bits = pointer.loadUnaligned(
                        fromByteOffset: (lastRowStart + index) * 2,
                        as: UInt16.self
                    )
                    return Float(Float16(bitPattern: bits))
                }
                if value > bestValue {
                    bestValue = value
                    bestToken = index
                }
            }

            let token = Int32(bestToken)
            decoderTokens.append(token)
            if token == endOfText {
                break
            }
        }

        return await WhisperTokenDecoder.shared.decode(decoderTokens.dropFirst(4))
    }
}

#endif

actor WhisperTokenDecoder {
    static let shared = WhisperTokenDecoder()

    private var vocabulary: [Int: String]?

    func decode(_ tokens: ArraySlice<Int32>) async -> String {
        if vocabulary == nil {
            vocabulary = await loadVocabulary()
        }

        let text = tokens.compactMap { token -> String? in
            guard token >= 0, token < 50257 else { return nil }
            return vocabulary?[Int(token)] ?? ""
        }
        .joined()
        .replacingOccurrences(of: "Ġ", with: " ")

        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func loadVocabulary() async -> [Int: String] {
        let cacheURL = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        )[0]
        .appendingPathComponent("whisper-large-v3-vocab.json")

        do {
            try FileManager.default.createDirectory(
                at: cacheURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )

            let data: Data
            if FileManager.default.fileExists(atPath: cacheURL.path) {
                data = try Data(contentsOf: cacheURL)
            } else if let bundledURL = Bundle.main.url(
                forResource: "whisper-large-v3-vocab",
                withExtension: "json"
            ) {
                data = try Data(contentsOf: bundledURL)
            } else {
                let remoteURL = URL(string:
                    "https://huggingface.co/openai/whisper-large-v3/resolve/main/vocab.json?download=true"
                )!
                let (downloaded, response) = try await URLSession.shared.data(from: remoteURL)
                guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                    return [:]
                }
                try downloaded.write(to: cacheURL, options: .atomic)
                data = downloaded
            }

            let vocabulary = try JSONDecoder().decode([String: Int].self, from: data)
            return Dictionary(uniqueKeysWithValues: vocabulary.map { ($0.value, $0.key) })
        } catch {
            return [:]
        }
    }
}

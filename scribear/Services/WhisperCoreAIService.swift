import Foundation
import ScribearCore

#if canImport(CoreAI)
import CoreAI
#endif

enum WhisperCoreAIError: LocalizedError {
    case coreAIUnavailable
    case modelNotBundled
    case vocabularyNotBundled
    case invalidModel
    case missingOutput
    case unsupportedModelShape

    var errorDescription: String? {
        switch self {
        case .coreAIUnavailable:
            return "Whisper needs Core AI, which the iOS Simulator does not have. Use a device."
        case .modelNotBundled:
            return "The Whisper large-v3 FP16 model is not bundled. Add whisper-large-v3_float16.aimodel to the app target."
        case .vocabularyNotBundled:
            return "The Whisper vocabulary is not bundled. Add whisper-large-v3-vocab.json to the app target."
        case .invalidModel:
            return "The bundled Whisper model is invalid."
        case .missingOutput:
            return "Whisper did not return logits."
        case .unsupportedModelShape:
            return "The Whisper model has an unsupported input or output shape."
        }
    }
}

struct WhisperResult: Sendable {
    let text: String
    /// Over the written tokens, including the one that ends the text.
    let meanLogProbability: Float
}

#if canImport(CoreAI)

@available(iOS 27.0, *)
actor WhisperCoreAIModel {
    @MainActor private static var loading: Task<WhisperCoreAIModel, any Error>?

    /// The one loaded copy; the model takes several gigabytes.
    @MainActor
    static func shared() async throws -> WhisperCoreAIModel {
        let task = loading ?? Task { try await WhisperCoreAIModel() }
        loading = task
        do {
            return try await task.value
        } catch {
            loading = nil
            throw error
        }
    }

    private let function: InferenceFunction
    private let tokenDecoder: WhisperTokenDecoder

    init(bundle: Bundle = .main) async throws {
        guard let modelURL = bundle.url(
            forResource: "whisper-large-v3_float16",
            withExtension: "aimodel"
        ) else {
            throw WhisperCoreAIError.modelNotBundled
        }
        guard let vocabularyURL = bundle.url(
            forResource: "whisper-large-v3-vocab",
            withExtension: "json"
        ) else {
            throw WhisperCoreAIError.vocabularyNotBundled
        }
        tokenDecoder = try WhisperTokenDecoder(vocabulary: Data(contentsOf: vocabularyURL))

        // Prefer the GPU delegate for this exported asset. Its CPU/ANE
        // specialization is unavailable on the target iPad architecture.
        let options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        let model = try await AIModel(contentsOf: modelURL, options: options)
        guard let loadedFunction = try model.loadFunction(named: "main") else {
            throw WhisperCoreAIError.invalidModel
        }
        function = loadedFunction
    }

    func transcribe(features: [Float], maxTokens: Int = 224) async throws -> WhisperResult {
        guard features.count == WhisperFeatureExtractor.featureCount * WhisperFeatureExtractor.frameCount else {
            throw WhisperCoreAIError.unsupportedModelShape
        }

        var featureArray = await NDArray(
            shape: [1, WhisperFeatureExtractor.featureCount, WhisperFeatureExtractor.frameCount],
            scalarType: .float16
        )
        var featureRawView = featureArray.mutableRawView()
        var featureBytes = featureRawView.mutableBytes
        for index in features.indices {
            let bits = Float16(features[index]).bitPattern
            featureBytes.storeBytes(of: bits, toByteOffset: index * 2, as: UInt16.self)
        }

        let prompt = WhisperTokens.englishPrompt
        var decoderTokens = prompt
        var logProbabilities: [Float] = []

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

            let lastRow = logitsRawView.withUnsafeBytes { pointer, _, _ in
                (valueCount - vocabularySize..<valueCount).map { index in
                    Float(Float16(bitPattern: pointer.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)))
                }
            }
            let (token, logProbability) = mostLikelyToken(in: lastRow)
            logProbabilities.append(logProbability)
            decoderTokens.append(token)
            if token == WhisperTokens.endOfText {
                break
            }
        }

        return WhisperResult(
            text: tokenDecoder.decode(decoderTokens.dropFirst(prompt.count)),
            meanLogProbability: logProbabilities.reduce(0, +) / Float(max(1, logProbabilities.count))
        )
    }
}

#else

/// The iOS Simulator SDK has no Core AI. This lets the rest of the app build
/// and run there; choosing Whisper reports an error.
actor WhisperCoreAIModel {
    static func shared() async throws -> WhisperCoreAIModel {
        throw WhisperCoreAIError.coreAIUnavailable
    }

    func transcribe(features: [Float]) async throws -> WhisperResult {
        throw WhisperCoreAIError.coreAIUnavailable
    }
}

#endif

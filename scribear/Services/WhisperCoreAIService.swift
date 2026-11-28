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
            return "The Whisper model is not bundled. Add whisper-large-v3-turbo.aimodel to the app target."
        case .vocabularyNotBundled:
            return "The Whisper vocabulary is not bundled. Add whisper-large-v3-vocab.json to the app target."
        case .invalidModel:
            return "The bundled Whisper model is invalid."
        case .missingOutput:
            return "Whisper did not return its result."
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

    /// Runs once per segment.
    private let encode: InferenceFunction
    /// Runs once per token. Its state holds the earlier tokens' keys and values.
    private let decode: InferenceFunction
    private let emptyCache: NDArray
    private let tokenDecoder: WhisperTokenDecoder

    init(bundle: Bundle = .main) async throws {
        guard let modelURL = bundle.url(forResource: "whisper-large-v3-turbo", withExtension: "aimodel") else {
            throw WhisperCoreAIError.modelNotBundled
        }
        guard let vocabularyURL = bundle.url(forResource: "whisper-large-v3-vocab", withExtension: "json") else {
            throw WhisperCoreAIError.vocabularyNotBundled
        }
        tokenDecoder = try WhisperTokenDecoder(vocabulary: Data(contentsOf: vocabularyURL))

        let options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        let model = try await AIModel(contentsOf: modelURL, options: options)
        guard let encode = try model.loadFunction(named: "encode"),
              let decode = try model.loadFunction(named: "decode"),
              case .ndArray(let cache)? = model.functionDescriptor(for: "decode")?.stateDescriptor(of: "key_cache") else {
            throw WhisperCoreAIError.invalidModel
        }
        self.encode = encode
        self.decode = decode
        emptyCache = NDArray(scalars: [Float16](repeating: 0, count: cache.shape.reduce(1, *)), shape: cache.shape)
    }

    func transcribe(features: [Float]) async throws -> WhisperResult {
        let shape = [1, WhisperFeatureExtractor.featureCount, WhisperFeatureExtractor.frameCount]
        guard features.count == shape.reduce(1, *) else {
            throw WhisperCoreAIError.unsupportedModelShape
        }
        var encoded = try await encode.run(inputs: [
            "input_features": NDArray(scalars: features.map { Float16($0) }, shape: shape)
        ])
        guard let crossKeys = encoded.remove("cross_keys")?.ndArray,
              let crossValues = encoded.remove("cross_values")?.ndArray else {
            throw WhisperCoreAIError.missingOutput
        }

        let prompt = WhisperTokens.englishPrompt
        let capacity = emptyCache.shape[3]
        var keyCache = emptyCache
        var valueCache = emptyCache
        var tokens: [Int32] = []
        var totalLogProbability: Float = 0

        for position in 0..<capacity {
            let token = position < prompt.count ? prompt[position] : tokens[position - prompt.count]
            var states = InferenceFunction.MutableViews()
            states.insert(&keyCache, for: "key_cache")
            states.insert(&valueCache, for: "value_cache")
            var outputs = try await decode.run(
                inputs: [
                    "token": NDArray(scalars: [token], shape: [1, 1]),
                    "position": NDArray(scalars: [Int32(position)], shape: [1]),
                    "cross_keys": crossKeys,
                    "cross_values": crossValues
                ],
                states: states
            )
            // Up to the last prompt token, this only fills the cache.
            guard position >= prompt.count - 1 else { continue }
            guard let nextToken = outputs.remove("next_token")?.ndArray,
                  let logProbability = outputs.remove("log_probability")?.ndArray else {
                throw WhisperCoreAIError.missingOutput
            }
            tokens.append(nextToken.first(as: Int32.self))
            totalLogProbability += logProbability.first(as: Float.self)
            if tokens.last == WhisperTokens.endOfText { break }
        }
        return WhisperResult(
            text: tokenDecoder.decode(tokens),
            meanLogProbability: totalLogProbability / Float(tokens.count)
        )
    }
}

@available(iOS 27.0, *)
private extension NDArray {
    nonisolated func first<Scalar: BitwiseCopyable>(as type: Scalar.Type) -> Scalar {
        rawView().withUnsafeBytes { bytes, _, _ in bytes.loadUnaligned(as: type) }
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

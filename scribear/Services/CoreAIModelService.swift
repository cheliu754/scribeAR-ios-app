//
//  CoreAIModelService.swift
//  scribear
//
//  Purpose: Reserves the integration boundary for a custom Core AI model
//  compiled for Apple's hardware-accelerated runtime.
//  Connections: A future custom model resource will be loaded here, then
//  exposed to FoundationModelsService or another feature-specific service.
//  UI code should not load model assets or manage NPU execution directly.
//
//  Apple currently documents CoreAILanguageModel as the bridge for loading
//  exported Core AI resources into a FoundationModels LanguageModelSession.
//  That integration requires the Core AI model package and its Xcode package
//  dependency, so this file remains a compile-safe placeholder for now.
//

import Foundation

struct CoreAIModelConfiguration: Sendable {
    let bundledResourceName: String

    static let transcriptionAssistant = CoreAIModelConfiguration(
        bundledResourceName: "CustomTranscriptionModel"
    )
}

final class CoreAIModelService {
    let configuration: CoreAIModelConfiguration

    init(configuration: CoreAIModelConfiguration = .transcriptionAssistant) {
        self.configuration = configuration
    }

    // Future loading flow:
    // 1. Locate configuration.bundledResourceName in Bundle.main.
    // 2. Create CoreAILanguageModel(resourcesAt: modelURL).
    // 3. Pass that model to LanguageModelSession(model:).
    // 4. Keep the loaded session cached for repeated requests.
}

import AVFoundation
import Darwin
import Foundation
import OSLog
import WhisperKit

#if canImport(CoreAI)
import CoreAI
#endif

private let whisperBenchmarkLogger = Logger(subsystem: "edu.illinois.scribear", category: "WhisperBenchmark")

struct WhisperBenchmarkSampleResult: Codable {
    let sampleID: String
    let referenceTranscript: String
    let modelTranscript: String?
    let audioDurationSeconds: Double
    let inferenceDurationSeconds: Double?
    let realTimeFactor: Double?
    let wordErrorRate: Double?
    let error: String?
}

struct WhisperBenchmarkReport: Codable {
    let generatedAt: String
    let benchmark: String
    let deviceModel: String
    let osVersion: String
    let whisperModel: String
    let buildConfiguration: String
    let modelLoadTimeSeconds: Double?
    let residentMemoryBytesAfterRun: UInt64?
    let successfulSamples: Int
    let failedSamples: Int
    let meanWER: Double?
    let medianWER: Double?
    let meanInferenceTimeSeconds: Double?
    let meanRealTimeFactor: Double?
    let samples: [WhisperBenchmarkSampleResult]
}

#if canImport(CoreAI)
@available(iOS 27.0, *)
enum WhisperBenchmarkRunner {
    private static let coreAIOutputPrefix = "whisper_ipad"
    private static let whisperKitOutputPrefix = "whisperkit_ipad"

    static func runIfRequested() {
        #if DEBUG
        let requested = true
        #else
        let requested = CommandLine.arguments.contains("--run-whisper-benchmark")
        #endif
        guard requested else { return }
        Task {
            // Run the backends one after another so only one model is resident.
            await runAndWrite(prefix: coreAIOutputPrefix, backend: "Core AI", benchmark: runCoreAI)
            await runAndWrite(prefix: whisperKitOutputPrefix, backend: "WhisperKit", benchmark: runWhisperKit)
        }
    }

    private static func runAndWrite(
        prefix: String,
        backend: String,
        benchmark: () async throws -> WhisperBenchmarkReport
    ) async {
        do {
            let report = try await benchmark()
            try write(report: report, prefix: prefix)
            whisperBenchmarkLogger.notice("\(backend, privacy: .public) benchmark completed: successful=\(report.successfulSamples), failed=\(report.failedSamples)")
        } catch {
            whisperBenchmarkLogger.error("\(backend, privacy: .public) benchmark failed: \(error.localizedDescription, privacy: .public)")
            try? writeFailure(error, prefix: prefix)
        }
    }

    private static func runCoreAI() async throws -> WhisperBenchmarkReport {
        let references = try loadReferences()
        whisperBenchmarkLogger.notice("Loading Whisper large-v3 FP16 with Core AI")
        let loadStart = CFAbsoluteTimeGetCurrent()
        let model = try await WhisperCoreAIModel()
        let modelLoadTime = CFAbsoluteTimeGetCurrent() - loadStart
        whisperBenchmarkLogger.notice("Core AI model loaded in \(modelLoadTime, privacy: .public)s")

        let results = await benchmarkSamples(references) { samples in
            let features = WhisperAudioPreprocessor().makeInput(from: samples)
            return try await model.transcribe(features: features)
        }
        return makeReport(
            whisperModel: "openai/whisper-large-v3, Core AI FP16 aimodel",
            modelLoadTime: modelLoadTime,
            results: results
        )
    }

    private static func runWhisperKit() async throws -> WhisperBenchmarkReport {
        let references = try loadReferences()
        let variant = WhisperKitTranscriptionService.modelVariant
        whisperBenchmarkLogger.notice("Downloading WhisperKit \(variant, privacy: .public) if needed")
        // Download first so the measured load time excludes network time.
        let pipe = try await WhisperKit(WhisperKitConfig(model: variant, verbose: false, load: false))
        let loadStart = CFAbsoluteTimeGetCurrent()
        try await pipe.loadModels()
        let modelLoadTime = CFAbsoluteTimeGetCurrent() - loadStart
        whisperBenchmarkLogger.notice("WhisperKit model loaded in \(modelLoadTime, privacy: .public)s")

        let options = DecodingOptions(language: "en", skipSpecialTokens: true)
        let results = await benchmarkSamples(references) { samples in
            let transcription = try await pipe.transcribe(audioArray: samples, decodeOptions: options)
            return transcription.map(\.text).joined(separator: " ")
        }
        return makeReport(
            whisperModel: "openai/whisper-large-v3 turbo, WhisperKit \(variant) (Core ML)",
            modelLoadTime: modelLoadTime,
            results: results
        )
    }

    /// Times `transcribe` on each bundled sample, including feature extraction.
    private static func benchmarkSamples(
        _ references: [(String, String)],
        transcribe: ([Float]) async throws -> String
    ) async -> [WhisperBenchmarkSampleResult] {
        var results: [WhisperBenchmarkSampleResult] = []
        for (sampleID, reference) in references {
            do {
                let (samples, duration) = try loadAudio(sampleID: sampleID)
                let start = CFAbsoluteTimeGetCurrent()
                let transcript = try await transcribe(samples)
                let totalModelTime = CFAbsoluteTimeGetCurrent() - start
                let wer = wordErrorRate(reference: reference, hypothesis: transcript)
                whisperBenchmarkLogger.notice("sample=\(sampleID, privacy: .public) duration=\(duration, privacy: .public)s inference=\(totalModelTime, privacy: .public)s wer=\(wer, privacy: .public)")
                results.append(.init(
                    sampleID: sampleID,
                    referenceTranscript: reference,
                    modelTranscript: transcript,
                    audioDurationSeconds: duration,
                    inferenceDurationSeconds: totalModelTime,
                    realTimeFactor: totalModelTime / max(duration, 0.001),
                    wordErrorRate: wer,
                    error: nil
                ))
            } catch {
                whisperBenchmarkLogger.error("sample=\(sampleID, privacy: .public) error=\(error.localizedDescription, privacy: .public)")
                results.append(.init(
                    sampleID: sampleID,
                    referenceTranscript: reference,
                    modelTranscript: nil,
                    audioDurationSeconds: 0,
                    inferenceDurationSeconds: nil,
                    realTimeFactor: nil,
                    wordErrorRate: nil,
                    error: error.localizedDescription
                ))
            }
        }
        return results
    }

    private static func makeReport(
        whisperModel: String,
        modelLoadTime: Double,
        results: [WhisperBenchmarkSampleResult]
    ) -> WhisperBenchmarkReport {
        let wers = results.compactMap(\.wordErrorRate)
        let inferenceTimes = results.compactMap(\.inferenceDurationSeconds)
        let rtfs = results.compactMap(\.realTimeFactor)
        #if DEBUG
        let buildConfiguration = "Debug / iphoneos / arm64"
        #else
        let buildConfiguration = "Release / iphoneos / arm64"
        #endif
        return WhisperBenchmarkReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            benchmark: "LibriSpeech dev-clean",
            deviceModel: hardwareModelIdentifier(),
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            whisperModel: whisperModel,
            buildConfiguration: buildConfiguration,
            modelLoadTimeSeconds: modelLoadTime,
            residentMemoryBytesAfterRun: residentMemoryBytes(),
            successfulSamples: results.filter { $0.error == nil }.count,
            failedSamples: results.filter { $0.error != nil }.count,
            meanWER: wers.isEmpty ? nil : wers.reduce(0, +) / Double(wers.count),
            medianWER: median(wers),
            meanInferenceTimeSeconds: inferenceTimes.isEmpty ? nil : inferenceTimes.reduce(0, +) / Double(inferenceTimes.count),
            meanRealTimeFactor: rtfs.isEmpty ? nil : rtfs.reduce(0, +) / Double(rtfs.count),
            samples: results
        )
    }

    /// The device's hardware identifier, such as "iPad16,3".
    private static func hardwareModelIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        return withUnsafeBytes(of: &systemInfo.machine) { buffer in
            String(decoding: buffer.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    private static func loadReferences() throws -> [(String, String)] {
        guard let url = Bundle.main.url(forResource: "2277-149896.trans", withExtension: "txt") else {
            throw NSError(domain: "WhisperBenchmark", code: 1, userInfo: [NSLocalizedDescriptionKey: "LibriSpeech transcript resource missing"])
        }
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
        return lines.compactMap { line in
            let fields = line.split(separator: " ", maxSplits: 1)
            guard fields.count == 2, ["0000", "0001", "0002"].contains(String(fields[0].split(separator: "-").last!)) else { return nil }
            return (String(fields[0]), String(fields[1]))
        }
    }

    private static func loadAudio(sampleID: String) throws -> ([Float], Double) {
        guard let url = Bundle.main.url(forResource: sampleID, withExtension: "wav") else {
            throw NSError(domain: "WhisperBenchmark", code: 2, userInfo: [NSLocalizedDescriptionKey: "Audio resource missing: \(sampleID)"])
        }
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?.pointee else {
            throw NSError(domain: "WhisperBenchmark", code: 3, userInfo: [NSLocalizedDescriptionKey: "Audio is not float PCM: \(sampleID)"])
        }
        let samples = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        let duration = Double(buffer.frameLength) / format.sampleRate
        return (samples, duration)
    }

    private static func normalize(_ text: String) -> [String] {
        text.uppercased()
            .replacingOccurrences(of: "[^A-Z0-9' ]", with: " ", options: .regularExpression)
            .split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" })
            .map(String.init)
    }

    private static func wordErrorRate(reference: String, hypothesis: String) -> Double {
        let ref = normalize(reference)
        let hyp = normalize(hypothesis)
        var row = Array(0...hyp.count)
        for (i, refWord) in ref.enumerated() {
            var next = [i + 1]
            for (j, hypWord) in hyp.enumerated() {
                next.append(refWord == hypWord ? row[j] : 1 + min(row[j], next[j], row[j + 1]))
            }
            row = next
        }
        return Double(row.last ?? 0) / Double(max(ref.count, 1))
    }

    private static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        return sorted[sorted.count / 2]
    }

    private static func residentMemoryBytes() -> UInt64? {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: 1) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? UInt64(info.resident_size) : nil
    }

    private static func write(report: WhisperBenchmarkReport, prefix: String) throws {
        let directory = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let jsonURL = directory.appendingPathComponent("\(prefix)_results.json")
        let csvURL = directory.appendingPathComponent("\(prefix)_results.csv")
        let logURL = directory.appendingPathComponent("\(prefix)_diagnostic.log")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: jsonURL, options: .atomic)
        var csv = "sample_id,reference_transcript,model_transcript,audio_duration_seconds,inference_duration_seconds,real_time_factor,wer,error\n"
        for sample in report.samples {
            let inference = sample.inferenceDurationSeconds.map { String($0) } ?? ""
            let realTimeFactor = sample.realTimeFactor.map { String($0) } ?? ""
            let wer = sample.wordErrorRate.map { String($0) } ?? ""
            let fields = [
                sample.sampleID,
                sample.referenceTranscript,
                sample.modelTranscript ?? "",
                String(sample.audioDurationSeconds),
                inference,
                realTimeFactor,
                wer,
                sample.error ?? ""
            ]
            csv += fields.map { csvEscape($0) }.joined(separator: ",") + "\n"
        }
        try csv.write(to: csvURL, atomically: true, encoding: .utf8)
        let loadTime = report.modelLoadTimeSeconds.map { String($0) } ?? ""
        let memory = report.residentMemoryBytesAfterRun.map { String($0) } ?? ""
        let summary = "generated_at=\(report.generatedAt)\nsuccessful=\(report.successfulSamples)\nfailed=\(report.failedSamples)\nmodel_load_seconds=\(loadTime)\nresident_memory_bytes=\(memory)\n"
        try summary.write(to: logURL, atomically: true, encoding: .utf8)
    }

    private static func writeFailure(_ error: Error, prefix: String) throws {
        let directory = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        try "benchmark_error=\(error.localizedDescription)\n".write(to: directory.appendingPathComponent("\(prefix)_diagnostic.log"), atomically: true, encoding: .utf8)
    }

    private static func csvEscape(_ value: String) -> String {
        "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
}
#endif

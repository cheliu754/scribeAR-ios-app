import AVFoundation
import Darwin
import Foundation
import OSLog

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
    static func runIfRequested() {
        #if DEBUG
        let requested = true
        #else
        let requested = CommandLine.arguments.contains("--run-whisper-benchmark")
        #endif
        guard requested else { return }
        Task {
            do {
                let report = try await run()
                try write(report: report)
                whisperBenchmarkLogger.notice("Whisper benchmark completed: successful=\(report.successfulSamples), failed=\(report.failedSamples)")
            } catch {
                whisperBenchmarkLogger.error("Whisper benchmark failed: \(error.localizedDescription, privacy: .public)")
                try? writeFailure(error)
            }
        }
    }

    private static func run() async throws -> WhisperBenchmarkReport {
        let references = try loadReferences()
        whisperBenchmarkLogger.notice("Loading Whisper large-v3 FP16 on iPad")
        let loadStart = CFAbsoluteTimeGetCurrent()
        let model = try await WhisperCoreAIModel()
        let modelLoadTime = CFAbsoluteTimeGetCurrent() - loadStart
        whisperBenchmarkLogger.notice("Whisper model loaded in \(modelLoadTime, privacy: .public)s")

        var results: [WhisperBenchmarkSampleResult] = []
        for (sampleID, reference) in references {
            do {
                let (samples, duration) = try loadAudio(sampleID: sampleID)
                let featureStart = CFAbsoluteTimeGetCurrent()
                let features = WhisperAudioPreprocessor().makeInput(from: samples)
                let featureTime = CFAbsoluteTimeGetCurrent() - featureStart
                let inferenceStart = CFAbsoluteTimeGetCurrent()
                let transcript = try await model.transcribe(features: features)
                let inferenceTime = CFAbsoluteTimeGetCurrent() - inferenceStart
                let totalModelTime = featureTime + inferenceTime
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

        let wers = results.compactMap(\.wordErrorRate)
        let inferenceTimes = results.compactMap(\.inferenceDurationSeconds)
        let rtfs = results.compactMap(\.realTimeFactor)
        return WhisperBenchmarkReport(
            generatedAt: ISO8601DateFormatter().string(from: Date()),
            benchmark: "LibriSpeech dev-clean",
            deviceModel: "iPad Pro 11-inch (M4), iPad16,3",
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            whisperModel: "openai/whisper-large-v3, Core AI FP16 aimodel",
            buildConfiguration: "Debug / iphoneos / arm64",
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

    private static func write(report: WhisperBenchmarkReport) throws {
        let directory = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let jsonURL = directory.appendingPathComponent("whisper_ipad_results.json")
        let csvURL = directory.appendingPathComponent("whisper_ipad_results.csv")
        let logURL = directory.appendingPathComponent("whisper_ipad_diagnostic.log")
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

    private static func writeFailure(_ error: Error) throws {
        let directory = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        try "benchmark_error=\(error.localizedDescription)\n".write(to: directory.appendingPathComponent("whisper_ipad_diagnostic.log"), atomically: true, encoding: .utf8)
    }

    private static func csvEscape(_ value: String) -> String {
        "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
}
#endif

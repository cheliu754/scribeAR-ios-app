import AVFAudio
import CryptoKit
import Foundation
import OSLog
import ScribearCore
import WhisperKit

/// Transcribes the files of a benchmark manifest and saves the raw text.
/// Scoring happens off the device, in benchmark/score.py.
///
/// Launch arguments: `--benchmark whisper|whisperkit|speech|legacy-speech`,
/// `--mode offline|streaming`, `--manifest NAME`, and optionally
/// `--conditions a,b` and `--commit HASH`. Input is read from, and results are
/// written to, Documents/benchmark. See benchmark/README.md.
@MainActor
enum BenchmarkRunner {
    private struct Entry: Decodable {
        let id: String
        let condition: String
        let audio: String
        let seconds: Double
    }

    private struct Row: Encodable {
        let id: String
        let seconds: Double
        var text = ""
        var feature_seconds = 0.0
        var decode_seconds = 0.0
        var error: String?
    }

    private struct Run: Encodable {
        let backend: String
        let mode: String
        let commit: String
        let manifest: String
        let manifest_sha256: String
        let device: String
        let os: String
        let configuration: String
        let started: Date
        var load_seconds = 0.0
        var peak_memory_bytes: UInt64 = 0
    }

    private static let logger = Logger(subsystem: "edu.illinois.scribear", category: "Benchmark")

    static func runIfRequested() {
        guard let backend = argument("--benchmark") else { return }
        Task {
            do {
                try await run(backend: backend, mode: argument("--mode") ?? "streaming")
                logger.notice("Benchmark finished")
            } catch {
                logger.error("Benchmark failed: \(error.localizedDescription, privacy: .public)")
            }
            exit(0)
        }
    }

    private static func run(backend: String, mode: String) async throws {
        let directory = URL.documentsDirectory.appending(path: "benchmark")
        let manifestName = argument("--manifest") ?? "smoke"
        let manifest = try Data(contentsOf: directory.appending(path: "manifests/\(manifestName).jsonl"))
        let conditions = argument("--conditions")?.split(separator: ",").map(String.init)
        let entries = try manifest.split(separator: UInt8(ascii: "\n"))
            .map { try JSONDecoder().decode(Entry.self, from: $0) }
            .filter { conditions?.contains($0.condition) ?? true }

        var info = Run(
            backend: backend, mode: mode, commit: argument("--commit") ?? "unknown", manifest: manifestName,
            manifest_sha256: SHA256.hash(data: manifest).map { String(format: "%02x", $0) }.joined(),
            device: deviceModel(), os: ProcessInfo.processInfo.operatingSystemVersionString,
            configuration: isDebugBuild ? "Debug" : "Release", started: .now
        )

        let transcribe: (URL, inout Row) async throws -> Void
        let clock = ContinuousClock()
        var loadStart = clock.now
        switch (backend, mode) {
        case ("whisper", "offline"):
            let model = try await WhisperCoreAIModel.shared()
            let extractor = try WhisperFeatureExtractor()
            transcribe = { try await offline($0, model: model, extractor: extractor, row: &$1) }
        case ("whisper", "streaming"):
            _ = try await WhisperCoreAIModel.shared()
            transcribe = { try await streaming($0, recognizer: WhisperTranscriptionService(), row: &$1) }
        case ("whisperkit", "offline"):
            let pipe = try await WhisperKit(WhisperKitConfig(
                model: WhisperKitTranscriptionService.modelVariant, verbose: false, load: false))
            loadStart = clock.now  // Leaves the download out of the load time.
            try await pipe.loadModels()
            transcribe = { try await offline($0, pipe: pipe, row: &$1) }
        case ("speech", "streaming"):
            transcribe = { try await streaming($0, recognizer: SpeechTranscriptionService(), row: &$1) }
        case ("legacy-speech", "streaming"):
            transcribe = { try await streaming($0, recognizer: LegacySpeechRecognizer(), row: &$1) }
        default:
            throw CocoaError(.featureUnsupported)
        }
        info.load_seconds = (clock.now - loadStart).seconds

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        var output = Data()
        for entry in entries {
            var row = Row(id: entry.id, seconds: entry.seconds)
            do {
                try await transcribe(directory.appending(path: entry.audio), &row)
            } catch {
                row.error = error.localizedDescription
            }
            output += try encoder.encode(row) + Data("\n".utf8)
            logger.notice("\(entry.id, privacy: .public) \(row.error ?? "ok", privacy: .public)")
        }
        info.peak_memory_bytes = peakMemory()

        let results = directory.appending(path: "results")
        try FileManager.default.createDirectory(at: results, withIntermediateDirectories: true)
        let name = "\(manifestName)-\(backend)-\(mode)"
        try output.write(to: results.appending(path: "\(name).jsonl"))
        try encoder.encode(info).write(to: results.appending(path: "\(name).run.json"))
    }

    /// Decodes the whole file in consecutive 30 s windows.
    private static func offline(
        _ url: URL, model: WhisperCoreAIModel, extractor: WhisperFeatureExtractor, row: inout Row
    ) async throws {
        let samples = try samples(of: url)
        let clock = ContinuousClock()
        var texts: [String] = []
        for start in stride(from: 0, to: samples.count, by: WhisperFeatureExtractor.sampleCount) {
            let window = Array(samples[start..<min(start + WhisperFeatureExtractor.sampleCount, samples.count)])
            let began = clock.now
            let features = extractor.features(from: window)
            let extracted = clock.now
            texts.append(try await model.transcribe(features: features).text)
            row.feature_seconds += (extracted - began).seconds
            row.decode_seconds += (clock.now - extracted).seconds
        }
        row.text = texts.joined(separator: " ")
    }

    /// WhisperKit cuts the file into windows itself.
    private static func offline(_ url: URL, pipe: WhisperKit, row: inout Row) async throws {
        let samples = try samples(of: url)
        let began = ContinuousClock.now
        let results = try await pipe.transcribe(
            audioArray: samples, decodeOptions: DecodingOptions(language: "en", skipSpecialTokens: true))
        row.decode_seconds = (ContinuousClock.now - began).seconds
        row.text = results.map(\.text).joined(separator: " ")
    }

    private static func samples(of url: URL) throws -> [Float] {
        let ingest = SpeechAudioIngest()
        let replay = try AudioFileReplay(url: url)
        while let buffer = try replay.next() { try ingest.append(buffer) }
        return try ingest.finish()
    }

    /// Plays the file through the same path as a recording, as fast as the
    /// backend accepts it. `decode_seconds` is the whole time spent.
    private static func streaming(_ url: URL, recognizer: any LiveRecognizer, row: inout Row) async throws {
        var transcript = TranscriptUpdate()
        var failure: (any Error)?
        try await recognizer.start(onUpdate: { transcript = $0 }, onError: { failure = $0 })
        let began = ContinuousClock.now
        let ingest = SpeechAudioIngest()
        let replay = try AudioFileReplay(url: url)
        while let buffer = try replay.next() {
            try ingest.append(buffer)
            await recognizer.append(ingest.drain())
        }
        await recognizer.append(try ingest.finish())
        await recognizer.finish()
        row.decode_seconds = (ContinuousClock.now - began).seconds
        row.text = transcript.text
        row.error = failure?.localizedDescription
    }

    private static func argument(_ name: String) -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    private static var isDebugBuild: Bool {
        #if DEBUG
        true
        #else
        false
        #endif
    }

    private static func deviceModel() -> String {
        var system = utsname()
        uname(&system)
        return withUnsafeBytes(of: system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }

    private static func peakMemory() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? UInt64(info.ledger_phys_footprint_peak) : 0
    }
}

private extension Duration {
    var seconds: Double { self / .seconds(1) }
}

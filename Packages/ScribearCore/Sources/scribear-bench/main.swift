// Runs the app's audio front end over a manifest and writes Whisper features
// for benchmark/decode.py. See benchmark/README.md.

import Foundation
import ScribearCore

struct Entry: Decodable {
    let id: String
    let condition: String
    let audio: String
    let seconds: Double
}

struct IndexRow: Encodable {
    let id: String
    let seconds: Double
    let segments: [String]
}

/// The whole file in consecutive 30 s windows.
func offlineSegments(_ url: URL) throws -> [[Float]] {
    let ingest = SpeechAudioIngest()
    let replay = try AudioFileReplay(url: url)
    while let buffer = try replay.next() { try ingest.append(buffer) }
    let samples = try ingest.finish()
    return stride(from: 0, to: samples.count, by: WhisperFeatureExtractor.sampleCount).map {
        Array(samples[$0..<min($0 + WhisperFeatureExtractor.sampleCount, samples.count)])
    }
}

/// The segments the app would commit while recording the same audio.
func streamingSegments(_ url: URL, options: RecognitionOptions) throws -> [[Float]] {
    let ingest = SpeechAudioIngest()
    var segmenter = SpeechSegmenter(configuration: options.segmentation)
    var segments: [[Float]] = []
    let replay = try AudioFileReplay(url: url)
    while let buffer = try replay.next() {
        try ingest.append(buffer)
        segments += segmenter.append(ingest.drain())
    }
    segments += segmenter.append(try ingest.finish())
    if let last = segmenter.finish() { segments.append(last) }
    return segments.map(options.prepare)
}

var quietRoom = RecognitionOptions()
quietRoom.noiseRobustSegmentation = false
var denoised = RecognitionOptions()
denoised.noiseReduction = true
let modes: [String: (URL) throws -> [[Float]]] = [
    "offline": offlineSegments,
    "streaming": { try streamingSegments($0, options: .init()) },
    "streaming-quiet-room": { try streamingSegments($0, options: quietRoom) },
    "streaming-denoised": { try streamingSegments($0, options: denoised) },
]
let arguments = CommandLine.arguments
guard arguments.count >= 5, let segments = modes[arguments[1]] else {
    print("usage: scribear-bench offline|streaming|streaming-quiet-room|streaming-denoised MANIFEST ROOT OUTPUT_DIR [CONDITION ...]")
    exit(2)
}
let root = URL(fileURLWithPath: arguments[3])
let output = URL(fileURLWithPath: arguments[4])
let conditions = Set(arguments.dropFirst(5))
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

let entries = try String(contentsOfFile: arguments[2], encoding: .utf8)
    .split(separator: "\n")
    .map { try JSONDecoder().decode(Entry.self, from: Data($0.utf8)) }
    .filter { conditions.isEmpty || conditions.contains($0.condition) }
let extractor = try WhisperFeatureExtractor()
var index = Data()
for entry in entries {
    var names: [String] = []
    for segment in try segments(root.appendingPathComponent(entry.audio)) {
        let name = entry.id.replacingOccurrences(of: "/", with: "_") + "-\(names.count).f32"
        let features = extractor.features(from: segment)
        try features.withUnsafeBytes { Data($0) }.write(to: output.appendingPathComponent(name))
        names.append(name)
    }
    index += try JSONEncoder().encode(IndexRow(id: entry.id, seconds: entry.seconds, segments: names)) + Data("\n".utf8)
}
try index.write(to: output.appendingPathComponent("index.jsonl"))
print("\(entries.count) files written to \(output.path)")

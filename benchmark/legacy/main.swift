// Runs the feature extractor of commit 1042386 over a manifest, so the
// pre-fix baseline can be decoded like any other run. Built by features.sh.

import Accelerate
import AVFAudio
import Foundation

struct Entry: Decodable {
    let id: String
    let condition: String
    let audio: String
    let seconds: Double
}

let arguments = CommandLine.arguments
let root = URL(fileURLWithPath: arguments[2])
let output = URL(fileURLWithPath: arguments[3])
let conditions = Set(arguments.dropFirst(4))
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
print("vDSP_DFT_zrop_CreateSetup(400) is nil:", vDSP_DFT_zrop_CreateSetup(nil, 400, .FORWARD) == nil)

var index = ""
for line in try String(contentsOfFile: arguments[1], encoding: .utf8).split(separator: "\n") {
    let entry = try JSONDecoder().decode(Entry.self, from: Data(line.utf8))
    guard conditions.isEmpty || conditions.contains(entry.condition) else { continue }
    let file = try AVAudioFile(forReading: root.appendingPathComponent(entry.audio))
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
    try file.read(into: buffer)
    // As in the old live path, samples go in at the file's own rate.
    let samples = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    let features = WhisperAudioPreprocessor().makeInput(from: samples)
    let name = entry.id.replacingOccurrences(of: "/", with: "_") + ".f32"
    try features.withUnsafeBytes { Data($0) }.write(to: output.appendingPathComponent(name))
    index += "{\"id\": \"\(entry.id)\", \"seconds\": \(entry.seconds), \"segments\": [\"\(name)\"]}\n"
    print(entry.id, "min", features.min()!, "max", features.max()!)
}
try index.write(to: output.appendingPathComponent("index.jsonl"), atomically: true, encoding: .utf8)

import AVFAudio
import Foundation

/// Reads a file in tap-sized buffers at its own sample rate, as a microphone
/// would deliver it.
public final class AudioFileReplay {
    private static let chunk: AVAudioFrameCount = 1_024
    private let file: AVAudioFile

    public init(url: URL) throws {
        file = try AVAudioFile(forReading: url)
    }

    public func next() throws -> AVAudioPCMBuffer? {
        guard file.framePosition < file.length,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: Self.chunk)
        else { return nil }
        try file.read(into: buffer)
        return buffer.frameLength > 0 ? buffer : nil
    }
}

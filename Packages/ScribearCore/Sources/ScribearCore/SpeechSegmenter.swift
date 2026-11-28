import Accelerate
import Foundation

/// Cuts a 16 kHz stream into utterances at pauses, using frame energy.
///
/// A frame counts as speech when it is clearly louder than the recent noise
/// floor, so the threshold follows the room instead of being absolute.
public struct SpeechSegmenter: Sendable {
    public struct Configuration: Sendable {
        /// Silence that ends a segment.
        public var pauseSeconds = 0.9
        /// Longest segment; a longer one is cut at its quietest recent moment.
        public var maximumSeconds = 20.0
        /// Speech needed before a segment opens.
        public var onsetSeconds = 0.06
        /// Audio kept before the onset so soft first sounds survive.
        public var leadInSeconds = 0.6
        /// How far above the noise floor speech must be. Kept low because speech
        /// dropped in a noisy room costs far more than noise let through.
        public var marginDecibels: Float = 4
        /// Frames quieter than this are never speech.
        public var minimumDecibels: Float = -65

        public init() {}

        /// The first version's values. They commit text sooner but miss quiet
        /// speech in noise.
        public static let quietRoom: Self = {
            var configuration = Self()
            configuration.pauseSeconds = 0.6
            configuration.onsetSeconds = 0.09
            configuration.leadInSeconds = 0.3
            configuration.marginDecibels = 9
            return configuration
        }()
    }

    private static let frameLength = 480  // 30 ms
    private static let framesPerSecond = Double(WhisperFeatureExtractor.sampleRate) / Double(frameLength)
    /// The noise floor is a low percentile of this much recent audio.
    private static let floorFrames = Int(10 * framesPerSecond)

    private let configuration: Configuration
    private let pauseFrames: Int
    private let maximumFrames: Int
    private let onsetFrames: Int
    private let leadInFrames: Int

    private var partialFrame: [Float] = []
    private var recentLevels: [Float] = []
    /// Audio of the open segment, or the lead-in while none is open.
    private var samples: [Float] = []
    private var levels: [Float] = []
    private var isOpen = false
    private var loudRun = 0
    private var quietRun = 0

    public init(configuration: Configuration = .init()) {
        func frames(_ seconds: Double) -> Int { max(1, Int((seconds * Self.framesPerSecond).rounded())) }
        self.configuration = configuration
        pauseFrames = frames(configuration.pauseSeconds)
        maximumFrames = frames(configuration.maximumSeconds)
        onsetFrames = frames(configuration.onsetSeconds)
        leadInFrames = frames(configuration.leadInSeconds)
    }

    /// Audio of the segment still being spoken; empty during silence.
    public var openSegment: [Float] { isOpen ? samples : [] }

    /// Feeds audio and returns the segments it completed.
    public mutating func append(_ newSamples: [Float]) -> [[Float]] {
        partialFrame += newSamples
        var finished: [[Float]] = []
        var start = 0
        while partialFrame.count - start >= Self.frameLength {
            if let segment = consume(partialFrame[start..<(start + Self.frameLength)]) {
                finished.append(segment)
            }
            start += Self.frameLength
        }
        partialFrame.removeFirst(start)
        return finished
    }

    /// Ends the stream and returns the segment that was still open, if any.
    public mutating func finish() -> [Float]? {
        defer { self = SpeechSegmenter(configuration: configuration) }
        return isOpen ? samples + partialFrame : nil
    }

    private mutating func consume(_ frame: ArraySlice<Float>) -> [Float]? {
        let level = 20 * log10(max(vDSP.rootMeanSquare(frame), 1e-7))
        recentLevels.append(level)
        if recentLevels.count > Self.floorFrames { recentLevels.removeFirst() }
        let floor = recentLevels.sorted()[recentLevels.count / 10]
        let isLoud = level > max(floor + configuration.marginDecibels, configuration.minimumDecibels)

        samples += frame
        levels.append(level)
        loudRun = isLoud ? loudRun + 1 : 0
        quietRun = isLoud ? 0 : quietRun + 1

        guard isOpen else {
            if loudRun >= onsetFrames {
                isOpen = true
            } else {
                dropFrames(max(0, levels.count - leadInFrames - onsetFrames))
            }
            return nil
        }
        if quietRun >= pauseFrames {
            let segment = samples
            isOpen = false
            dropFrames(max(0, levels.count - leadInFrames))
            return segment
        }
        if levels.count >= maximumFrames {
            return cutAtQuietestFrame()
        }
        return nil
    }

    /// Splits a segment that reached the limit at the quietest frame of its
    /// second half and leaves the rest open.
    private mutating func cutAtQuietestFrame() -> [Float] {
        let half = levels.count / 2
        let cut = levels[half...].indices.min { levels[$0] < levels[$1] }! + 1
        let segment = Array(samples.prefix(cut * Self.frameLength))
        dropFrames(cut)
        return segment
    }

    private mutating func dropFrames(_ count: Int) {
        samples.removeFirst(count * Self.frameLength)
        levels.removeFirst(count)
    }
}

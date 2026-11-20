import ScribearCore

/// A speech recognition backend for one recording at a time.
///
/// Calls arrive in order: `start`, any number of `append`, then `finish`.
/// `append` may take as long as decoding does; audio waits in the caller.
@MainActor
protocol LiveRecognizer: AnyObject {
    /// Loads whatever the backend needs. `onError` reports problems the
    /// backend recovers from by itself; ones it cannot recover from are thrown.
    func start(
        onUpdate: @escaping @MainActor (TranscriptUpdate) -> Void,
        onError: @escaping @MainActor (any Error) -> Void
    ) async throws

    /// Feeds 16 kHz mono samples.
    func append(_ samples: [Float]) async

    /// Recognizes the audio still pending and reports the final transcript.
    func finish() async
}

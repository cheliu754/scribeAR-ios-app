import AVFAudio

actor AudioSessionController {
    private let session = AVAudioSession.sharedInstance()

    func activate() async throws {
        try session.setCategory(.record, mode: .measurement, options: [.allowBluetoothHFP])

        if #available(iOS 27.0, *) {
            try await session.activate(options: [])
        } else {
            try session.setActive(true)
        }
    }

    func deactivate() async {
        if #available(iOS 27.0, *) {
            try? await session.deactivate(options: .notifyOthersOnDeactivation)
        } else {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
        }
    }
}

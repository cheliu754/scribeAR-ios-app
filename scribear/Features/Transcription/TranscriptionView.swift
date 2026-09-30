//
//  TranscriptionView.swift
//  scribear
//
//  Purpose: Owns the user interface for starting and viewing a live transcription.
//

import SwiftUI

struct TranscriptionView: View {
    @State private var viewModel = TranscriptionViewModel()
    @State private var waveformSeed = UInt64.random(in: 0...UInt64.max)

    var body: some View {
        ZStack(alignment: .top) {
            Button {
                if viewModel.isRecording {
                    viewModel.stopRecording()
                } else {
                    viewModel.startRecording()
                }
            } label: {
                VStack(spacing: 12) {
                    FlowingWaveform(
                        audioLevels: viewModel.audioLevels,
                        seed: waveformSeed,
                        isRecording: viewModel.isRecording
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    Text(
                        viewModel.isRecording
                            ? "Stop Transcription"
                            : "Tap to Start Transcription"
                    )
                    .font(.headline)
                    .foregroundStyle(viewModel.isRecording ? .red : .primary)
                    .padding(.horizontal, 18)
                    .padding(.vertical, 12)
                    .glassEffect(
                        .regular.interactive(),
                        in: .capsule
                    )
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(
                viewModel.isRecording
                    ? "Stop transcription"
                    : "Start transcription"
            )
            .accessibilityHint(
                viewModel.isRecording
                    ? "Stops recording and transcription."
                    : "Starts recording and transcription."
            )

            transcriptionOutput
                .allowsHitTesting(false)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding()
        .background(Color(uiColor: .systemBackground).ignoresSafeArea())
    }

    private var transcriptionOutput: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let errorMessage = viewModel.errorMessage {
                Label(errorMessage, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.red)
                    .padding(.horizontal, 28)
                    .padding(.top, 28)
            } else if let transcript = viewModel.currentTranscript,
                      !transcript.text.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView {
                        Text(transcript.text)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                            .id("transcript-bottom")
                    }
                    .onAppear {
                        proxy.scrollTo("transcript-bottom", anchor: .bottom)
                    }
                    .onChange(of: transcript.text) { _, _ in
                        withAnimation(.easeOut(duration: 0.2)) {
                            proxy.scrollTo("transcript-bottom", anchor: .bottom)
                        }
                    }
                }
            } else if viewModel.isRecording {
                Text("Listening…")
                    .foregroundStyle(.secondary)
            } else {
                Text("Your transcription will appear here.")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(.horizontal, 28)
        .padding(.top, 28)
    }
}

#Preview {
    TranscriptionView()
}

//
//  TranscriptionView.swift
//  scribear
//
//  Purpose: Owns the user interface for starting and viewing a live transcription.
//

import ScribearCore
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
                // Ends above the controls, so the newest line is never hidden under them.
                .containerRelativeFrame(.vertical, alignment: .top) { height, _ in height * 0.42 }
                .allowsHitTesting(false)

            VStack(spacing: 10) {
                TranscriptionModelPicker(selection: $viewModel.selectedModel)
                    .disabled(viewModel.isRecording)

                if viewModel.selectedModel.supportsRecognitionOptions {
                    RecognitionOptionsMenu(options: $viewModel.recognitionOptions)
                        .disabled(viewModel.isRecording)
                }

                AudioGainControl(gain: $viewModel.inputGain)
                    .onChange(of: viewModel.inputGain) { _, newValue in
                        viewModel.setInputGain(newValue)
                    }
                    .disabled(!viewModel.selectedModel.supportsInputGain)
            }
            .padding(.horizontal, 28)
            .padding(.bottom, 96)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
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
            }
            if let transcript = viewModel.currentTranscript,
                      !transcript.text.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 0) {
                            Text(transcript.text)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                            Color.clear
                                .frame(height: 1)
                                .id("transcript-bottom")
                        }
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
            } else if let statusMessage = viewModel.statusMessage {
                Label(statusMessage, systemImage: "arrow.down.circle")
                    .foregroundStyle(.secondary)
            } else if viewModel.errorMessage != nil {
                EmptyView()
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

private struct TranscriptionModelPicker: View {
    @Binding private var selection: TranscriptionModel

    init(selection: Binding<TranscriptionModel>) {
        _selection = selection
    }

    var body: some View {
        Picker("Transcription model", selection: $selection) {
            ForEach(TranscriptionModel.allCases) { model in
                Text(model.displayName)
                    .tag(model)
            }
        }
        .pickerStyle(.menu)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .glassEffect(.regular, in: .rect(cornerRadius: 16))
        .accessibilityLabel("Transcription model")
    }
}

private struct RecognitionOptionsMenu: View {
    @Binding var options: RecognitionOptions

    var body: some View {
        Menu {
            Toggle("Noise-robust segmentation", isOn: $options.noiseRobustSegmentation)
            Toggle("Noise reduction", isOn: $options.noiseReduction)
            Toggle("Drop unlikely text", isOn: $options.rejectsUnlikelyText)
        } label: {
            Label("Speech processing", systemImage: "slider.horizontal.3")
        }
        .menuActionDismissBehavior(.disabled)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .glassEffect(.regular, in: .rect(cornerRadius: 16))
    }
}

private struct AudioGainControl: View {
    @Binding private var gain: Double

    init(gain: Binding<Double>) {
        _gain = gain
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("Waveform gain", systemImage: "waveform.path.ecg")
                Spacer()
                HStack(spacing: 2) {
                    Text(gain, format: .number.precision(.fractionLength(1)))
                    Text("×")
                }
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: $gain, in: 1...4, step: 0.1)
                .accessibilityLabel("Waveform gain")
                .accessibilityValue(Text(gain, format: .number.precision(.fractionLength(1))))
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .glassEffect(.regular, in: .rect(cornerRadius: 16))
    }
}

#Preview {
    TranscriptionView()
}

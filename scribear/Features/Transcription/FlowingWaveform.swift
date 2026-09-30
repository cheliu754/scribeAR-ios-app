//
//  FlowingWaveform.swift
//  scribear
//
//  Purpose: Draws a full-screen, icon-like waveform made from animated
//  vertical bars.
//  Connections: TranscriptionView passes audioLevels from
//  TranscriptionViewModel. Before recording, the view uses a seeded random
//  profile for an organic idle animation. Once recording starts, only supplied
//  audio levels control the bars; until microphone levels are connected, they
//  remain at a small baseline.
//

import SwiftUI

struct FlowingWaveform: View {
    let audioLevels: [CGFloat]
    let seed: UInt64
    let isRecording: Bool

    @State private var verticalProgress: CGFloat = 0.0

    private let barCount = 72
    private let idleAmplitudes: [CGFloat]
    private let idlePhaseOffsets: [Double]
    private let idleSpeeds: [Double]

    init(
        audioLevels: [CGFloat],
        seed: UInt64,
        isRecording: Bool = false
    ) {
        self.audioLevels = audioLevels
        self.seed = seed
        self.isRecording = isRecording

        var generator = SeededRandomNumberGenerator(seed: seed)

        idleAmplitudes = (0..<barCount).map { _ in
            CGFloat(generator.nextDouble())
        }

        idlePhaseOffsets = (0..<barCount).map { _ in
            generator.nextDouble() * .pi * 2.0
        }

        idleSpeeds = (0..<barCount).map { _ in
            1.8 + generator.nextDouble() * 1.2
        }
    }

    var body: some View {
        GeometryReader { geometry in
            TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { timeline in
                Canvas { context, size in
                    let time = timeline.date.timeIntervalSinceReferenceDate
                    let spacing: CGFloat = 4.0
                    let availableWidth = size.width - spacing * CGFloat(barCount - 1)
                    let barWidth = max(2.0, availableWidth / CGFloat(barCount))
                    let centerY = size.height / 2.0
                    let maximumBarHeight = size.height * 0.82

                    for index in 0..<barCount {
                        let idleLevel = idleLevel(
                            for: index,
                            time: time
                        )

                        let liveLevel: CGFloat

                        if isRecording {
                            liveLevel = audioLevels.indices.contains(index)
                                ? max(0.04, min(audioLevels[index], 1.0))
                                : 0.04
                        } else {
                            liveLevel = idleLevel
                        }

                        let barHeight = max(
                            6.0,
                            liveLevel * maximumBarHeight
                        )

                        let x = CGFloat(index) * (barWidth + spacing)
                        let rect = CGRect(
                            x: x,
                            y: centerY - barHeight / 2.0,
                            width: barWidth,
                            height: barHeight
                        )

                        context.fill(
                            Path(
                                roundedRect: rect,
                                cornerRadius: barWidth / 2.0
                            ),
                            with: .color(.blue.opacity(0.28))
                        )
                    }
                }
            }
            .scaleEffect(
                x: 1.0,
                y: 1.0 - (verticalProgress * 0.68),
                anchor: .center
            )
            .offset(
                y: geometry.size.height * 0.42 * verticalProgress
            )
            .animation(
                .easeInOut(duration: 2.0),
                value: verticalProgress
            )
        }
        .onAppear {
            verticalProgress = isRecording ? 1.0 : 0.0
        }
        .onChange(of: isRecording) { _, recording in
            verticalProgress = recording ? 1.0 : 0.0
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .drawingGroup()
        .allowsHitTesting(false)
    }

    private func idleLevel(for index: Int, time: TimeInterval) -> CGFloat {
        let position = CGFloat(index) / CGFloat(max(barCount - 1, 1))
        let primaryWave = sin(
            position * .pi * 3.0
                - time * idleSpeeds[index]
                + idlePhaseOffsets[index]
        )
        let secondaryWave = sin(
            position * .pi * 8.0
                + time * 1.5
                + idlePhaseOffsets[index] * 0.5
        )

        return min(
            1.0,
            0.10
                + idleAmplitudes[index] * 0.22
                + abs(primaryWave) * 0.32
                + abs(secondaryWave) * 0.12
        )
    }
}

private struct SeededRandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed == 0 ? 0xA5A5_A5A5_A5A5_A5A5 : seed
    }

    mutating func nextDouble() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
}

#Preview {
    FlowingWaveform(
        audioLevels: [],
        seed: 0x5343_5249_4245_4152
    )
    .background(.black)
}

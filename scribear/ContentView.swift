//
//  ContentView.swift
//  scribear
//
//  Purpose: Composes the primary two-pane Liquid Glass interface.
//  Connections: The app entry point presents ContentView; this screen will
//  eventually host TranscriptionView in the detail pane and HistoryView in
//  the sidebar, while those features use the shared services and models.
//

import SwiftUI

struct ContentView: View {
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    /// On iPhone the two panes collapse into one; start on the recording screen.
    @State private var compactColumn: NavigationSplitViewColumn = .detail

    private let chatHistory = [
        "Team standup — Today",
        "Product ideas — Yesterday",
        "Interview notes — Sep 28",
        "Project planning — Sep 26"
    ]

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility, preferredCompactColumn: $compactColumn) {
            historyPane
                .navigationSplitViewColumnWidth(min: 220, ideal: 260, max: 320)
        } detail: {
            TranscriptionView()
                .navigationTitle("ScribeAR")
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Button {
                    withAnimation {
                        columnVisibility = columnVisibility == .detailOnly ? .all : .detailOnly
                    }
                } label: {
                    Image(systemName: "sidebar.left")
                }
                .accessibilityLabel(columnVisibility == .detailOnly ? "Show chat history" : "Hide chat history")
            }
        }
    }

    private var historyPane: some View {
        VStack(alignment: .leading, spacing: 20) {
            Label("History", systemImage: "clock.arrow.circlepath")
                .font(.title2.weight(.semibold))
                .padding(.horizontal, 4)

            if chatHistory.isEmpty {
                ContentUnavailableView(
                    "No Previous Chats",
                    systemImage: "bubble.left.and.bubble.right",
                    description: Text("Your transcriptions will appear here.")
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 10) {
                        ForEach(chatHistory, id: \.self) { chat in
                            Button {
                                // Select a previous chat here when chat persistence is added.
                            } label: {
                                HStack(spacing: 12) {
                                    Image(systemName: "bubble.left")
                                        .foregroundStyle(.tint)

                                    Text(chat)
                                        .font(.body)
                                        .foregroundStyle(.primary)
                                        .multilineTextAlignment(.leading)

                                    Spacer(minLength: 0)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 14)
                                .padding(.vertical, 12)
                            }
                            .buttonStyle(.plain)
                            .glassEffect(in: .rect(cornerRadius: 14))
                        }
                    }
                    .padding(4)
                }
            }

            Spacer(minLength: 0)
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(uiColor: .secondarySystemBackground))
        .overlay(alignment: .trailing) {
            Rectangle()
                .fill(Color.primary.opacity(0.14))
                .frame(width: 1)
                .accessibilityHidden(true)
        }
    }

    private var transcriptionPane: some View {
        ZStack {
            Color(.systemGroupedBackground)
                .ignoresSafeArea()

            VStack(spacing: 18) {
                Image(systemName: "waveform")
                    .font(.system(size: 42, weight: .medium))
                    .foregroundStyle(.tint)

                Text("Start transcription")
                    .font(.title2.weight(.semibold))
            }
            .frame(maxWidth: 520, maxHeight: 320)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .glassEffect(in: .rect(cornerRadius: 28))
            .padding(28)
        }
        .navigationTitle("Scribear")
    }
}

#Preview {
    ContentView()
}

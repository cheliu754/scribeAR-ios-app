//
//  HistoryView.swift
//  scribear
//
//  Purpose: Owns the list of previously saved transcripts.
//  Connections: It will receive Transcript values from a persistence layer
//  or shared app state, then allow ContentView to display them in the sidebar
//  and open one in the transcription detail area.
//

import SwiftUI

struct HistoryView: View {
    let transcripts: [Transcript]

    var body: some View {
        List(transcripts) { transcript in
            VStack(alignment: .leading, spacing: 4) {
                Text(transcript.title)
                    .font(.headline)

                Text(transcript.createdAt, style: .date)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .navigationTitle("History")
    }
}

#Preview {
    HistoryView(transcripts: [
        Transcript(title: "Example chat", text: "A saved transcription.")
    ])
}

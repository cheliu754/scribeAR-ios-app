//
//  scribearApp.swift
//  scribear
//
//  Created by Juno  Tripathi on 8/31/26.
//
//  Purpose: Defines the application's SwiftUI entry point and scene.
//  Connections: The @main type is launched by the system and creates the
//  WindowGroup that presents ContentView, the root of the feature UI.

import SwiftUI

@main
struct scribearApp: App {
    init() {
        BenchmarkRunner.runIfRequested()
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}

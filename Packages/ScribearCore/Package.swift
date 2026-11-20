// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ScribearCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "ScribearCore", targets: ["ScribearCore"])
    ],
    targets: [
        .target(name: "ScribearCore", resources: [.copy("Resources/mel_filters_128.f32")]),
        .executableTarget(name: "scribear-bench", dependencies: ["ScribearCore"]),
        .testTarget(
            name: "ScribearCoreTests",
            dependencies: ["ScribearCore"],
            resources: [.copy("Fixtures")]
        ),
    ]
)

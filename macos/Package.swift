// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LLM",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "LLM", targets: ["App"]),
    ],
    targets: [
        .target(name: "Core"),
        .target(name: "Design"),
        .executableTarget(
            name: "App",
            dependencies: ["Core", "Design"],
            resources: [.process("Resources")]
        ),
        .testTarget(
            name: "CoreTests",
            dependencies: ["Core"]
        ),
    ]
)

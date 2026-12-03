// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "AnankeDashboard",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(name: "AnankeDashboard", path: "Sources/AnankeDashboard"),
        .testTarget(name: "AnankeDashboardTests", dependencies: ["AnankeDashboard"])
    ]
)

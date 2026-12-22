// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TeluguTFRecords",
    platforms: [.iOS(.v15), .macOS(.v12)],
    products: [
        .library(name: "TeluguTFRecords", targets: ["TeluguTFRecords"])
    ],
    targets: [
        .target(name: "TeluguTFRecords"),
        .testTarget(name: "TeluguTFRecordsTests", dependencies: ["TeluguTFRecords"])
    ]
)

import Foundation

/// One labelled grayscale image (row-major, one byte per pixel).
public struct TeluguSample: Equatable {
    public var width: Int
    public var height: Int
    public var pixels: [UInt8]
    public var label: UInt8

    public init(width: Int, height: Int, pixels: [UInt8], label: UInt8) {
        precondition(pixels.count == width * height, "pixel count must equal width * height")
        self.width = width
        self.height = height
        self.pixels = pixels
        self.label = label
    }

    public var character: Character? { TeluguCharacters.character(for: label) }
}

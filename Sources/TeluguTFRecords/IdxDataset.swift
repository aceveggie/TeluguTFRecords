import Foundation

public enum DatasetError: Error, Equatable {
    case invalidMagic(expected: UInt32, found: UInt32)
    case truncated
    case countMismatch(images: Int, labels: Int)
    case malformedRecord(String)
    case checksumMismatch
}

/// Reader for the (uncompressed) MNIST idx files that hold the Telugu data.
public enum IdxDataset {
    static let imageMagic: UInt32 = 2051
    static let labelMagic: UInt32 = 2049

    /// Loads images and labels and zips them into samples.
    public static func load(imagesURL: URL, labelsURL: URL) throws -> [TeluguSample] {
        let (images, rows, cols) = try readImages(try Data(contentsOf: imagesURL))
        let labels = try readLabels(try Data(contentsOf: labelsURL))
        guard images.count == labels.count else {
            throw DatasetError.countMismatch(images: images.count, labels: labels.count)
        }
        return zip(images, labels).map {
            TeluguSample(width: cols, height: rows, pixels: $0, label: $1)
        }
    }

    static func readImages(_ data: Data) throws -> (images: [[UInt8]], rows: Int, cols: Int) {
        let bytes = [UInt8](data)
        guard bytes.count >= 16 else { throw DatasetError.truncated }
        let magic = bigEndianUInt32(bytes, at: 0)
        guard magic == imageMagic else {
            throw DatasetError.invalidMagic(expected: imageMagic, found: magic)
        }
        let count = Int(bigEndianUInt32(bytes, at: 4))
        let rows = Int(bigEndianUInt32(bytes, at: 8))
        let cols = Int(bigEndianUInt32(bytes, at: 12))
        let size = rows * cols
        guard bytes.count >= 16 + count * size else { throw DatasetError.truncated }
        let images = (0..<count).map { i -> [UInt8] in
            let start = 16 + i * size
            return Array(bytes[start..<start + size])
        }
        return (images, rows, cols)
    }

    static func readLabels(_ data: Data) throws -> [UInt8] {
        let bytes = [UInt8](data)
        guard bytes.count >= 8 else { throw DatasetError.truncated }
        let magic = bigEndianUInt32(bytes, at: 0)
        guard magic == labelMagic else {
            throw DatasetError.invalidMagic(expected: labelMagic, found: magic)
        }
        let count = Int(bigEndianUInt32(bytes, at: 4))
        guard bytes.count >= 8 + count else { throw DatasetError.truncated }
        return Array(bytes[8..<8 + count])
    }

    private static func bigEndianUInt32(_ b: [UInt8], at i: Int) -> UInt32 {
        (UInt32(b[i]) << 24) | (UInt32(b[i + 1]) << 16) | (UInt32(b[i + 2]) << 8) | UInt32(b[i + 3])
    }
}

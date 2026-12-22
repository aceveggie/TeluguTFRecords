import Foundation

/// Reads and writes TFRecord files holding `TeluguSample`s, using the same
/// Example schema as the original dataset files:
/// `height`, `width` (int64), `image_raw` (uint8 bytes), `label_raw` (1 uint8 byte).
public enum TFRecordIO {

    // MARK: Write

    public static func write(_ samples: [TeluguSample], to url: URL) throws {
        var out = Data()
        for s in samples {
            let payload = ExampleCoding.encode([
                "height": .int64(Int64(s.height)),
                "width": .int64(Int64(s.width)),
                "image_raw": .bytes(s.pixels),
                "label_raw": .bytes([s.label]),
            ])
            var length = UInt64(payload.count).littleEndian
            let lengthBytes = withUnsafeBytes(of: &length) { Array($0) }
            out.append(contentsOf: lengthBytes)
            out.append(contentsOf: littleEndianBytes(CRC32C.masked(lengthBytes)))
            out.append(contentsOf: payload)
            out.append(contentsOf: littleEndianBytes(CRC32C.masked(payload)))
        }
        try out.write(to: url, options: .atomic)
    }

    // MARK: Read

    public static func read(from url: URL, verifyChecksums: Bool = true) throws -> [TeluguSample] {
        let bytes = [UInt8](try Data(contentsOf: url, options: .mappedIfSafe))
        var samples: [TeluguSample] = []
        var pos = 0
        while pos < bytes.count {
            guard pos + 12 <= bytes.count else { throw DatasetError.truncated }
            let lengthBytes = Array(bytes[pos..<pos + 8])
            let length = Int(lengthBytes.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) })
            if verifyChecksums, littleEndianUInt32(bytes, at: pos + 8) != CRC32C.masked(lengthBytes) {
                throw DatasetError.checksumMismatch
            }
            pos += 12
            guard pos + length + 4 <= bytes.count else { throw DatasetError.truncated }
            let payload = Array(bytes[pos..<pos + length])
            if verifyChecksums, littleEndianUInt32(bytes, at: pos + length) != CRC32C.masked(payload) {
                throw DatasetError.checksumMismatch
            }
            pos += length + 4
            samples.append(try sample(from: payload))
        }
        return samples
    }

    private static func sample(from payload: [UInt8]) throws -> TeluguSample {
        let f = try ExampleCoding.decode(payload)
        guard case .int64(let height)? = f["height"],
              case .int64(let width)? = f["width"],
              case .bytes(let pixels)? = f["image_raw"],
              case .bytes(let label)? = f["label_raw"],
              let labelByte = label.first,
              pixels.count == Int(width * height)
        else { throw DatasetError.malformedRecord("missing or inconsistent features") }
        return TeluguSample(width: Int(width), height: Int(height), pixels: pixels, label: labelByte)
    }

    private static func littleEndianBytes(_ v: UInt32) -> [UInt8] {
        (0..<4).map { UInt8((v >> (8 * UInt32($0))) & 0xFF) }
    }

    private static func littleEndianUInt32(_ b: [UInt8], at i: Int) -> UInt32 {
        (0..<4).reduce(UInt32(0)) { $0 | UInt32(b[i + $1]) << (8 * UInt32($1)) }
    }
}

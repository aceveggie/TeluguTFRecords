import Foundation

/// Hand-rolled protobuf encoding of `tf.train.Example`, limited to the
/// int64 and bytes features this dataset uses. No TensorFlow dependency.
enum ExampleCoding {
    enum Feature: Equatable {
        case int64(Int64)
        case bytes([UInt8])
    }

    // MARK: Encode

    static func encode(_ features: [String: Feature]) -> [UInt8] {
        var featuresMsg: [UInt8] = []
        for key in features.keys.sorted() {
            var feature: [UInt8] = []
            switch features[key]! {
            case .int64(let v):
                var list: [UInt8] = []
                appendField(1, &list, packed: varint(UInt64(bitPattern: v)))  // Int64List.value (packed)
                appendField(3, &feature, packed: list)                         // Feature.int64_list
            case .bytes(let v):
                var list: [UInt8] = []
                appendField(1, &list, packed: v)                               // BytesList.value
                appendField(1, &feature, packed: list)                         // Feature.bytes_list
            }
            var entry: [UInt8] = []                                            // map<string, Feature> entry
            appendField(1, &entry, packed: Array(key.utf8))
            appendField(2, &entry, packed: feature)
            appendField(1, &featuresMsg, packed: entry)                        // Features.feature
        }
        var example: [UInt8] = []
        appendField(1, &example, packed: featuresMsg)                          // Example.features
        return example
    }

    private static func varint(_ value: UInt64) -> [UInt8] {
        var v = value, out: [UInt8] = []
        while v >= 0x80 { out.append(UInt8(v & 0x7F) | 0x80); v >>= 7 }
        out.append(UInt8(v))
        return out
    }

    /// Appends a length-delimited field (wire type 2).
    private static func appendField(_ number: UInt64, _ out: inout [UInt8], packed payload: [UInt8]) {
        out += varint(number << 3 | 2)
        out += varint(UInt64(payload.count))
        out += payload
    }

    // MARK: Decode

    static func decode(_ bytes: [UInt8]) throws -> [String: Feature] {
        var result: [String: Feature] = [:]
        var top = Reader(bytes)
        while !top.atEnd {
            let (field, payload) = try top.nextField()
            guard field == 1, let featuresBytes = payload else { continue }   // Example.features
            var features = Reader(featuresBytes)
            while !features.atEnd {
                let (f, entryBytes) = try features.nextField()
                guard f == 1, let entryBytes else { continue }
                var entry = Reader(entryBytes)
                var key: String?
                var value: Feature?
                while !entry.atEnd {
                    let (ef, p) = try entry.nextField()
                    guard let p else { continue }
                    if ef == 1 { key = String(decoding: p, as: UTF8.self) }
                    if ef == 2 { value = try decodeFeature(p) }
                }
                if let key, let value { result[key] = value }
            }
        }
        return result
    }

    private static func decodeFeature(_ bytes: [UInt8]) throws -> Feature? {
        var r = Reader(bytes)
        while !r.atEnd {
            let (field, payload) = try r.nextField()
            guard let payload else { continue }
            var list = Reader(payload)
            switch field {
            case 1:  // bytes_list
                while !list.atEnd {
                    let (f, p) = try list.nextField()
                    if f == 1, let p { return .bytes(p) }
                }
            case 3:  // int64_list (packed or unpacked)
                while !list.atEnd {
                    let (f, p, v) = try list.nextFieldOrVarint()
                    if f == 1 {
                        if let v { return .int64(Int64(bitPattern: v)) }
                        if let p { var pr = Reader(p); return .int64(Int64(bitPattern: try pr.readVarint())) }
                    }
                }
            default: break
            }
        }
        return nil
    }

    private struct Reader {
        let bytes: [UInt8]
        var pos = 0
        init(_ bytes: [UInt8]) { self.bytes = bytes }
        var atEnd: Bool { pos >= bytes.count }

        mutating func readVarint() throws -> UInt64 {
            var result: UInt64 = 0, shift: UInt64 = 0
            while true {
                guard pos < bytes.count, shift < 64 else { throw DatasetError.malformedRecord("bad varint") }
                let b = bytes[pos]; pos += 1
                result |= UInt64(b & 0x7F) << shift
                if b & 0x80 == 0 { return result }
                shift += 7
            }
        }

        /// Returns the field number and its payload (nil for non length-delimited fields).
        mutating func nextField() throws -> (UInt64, [UInt8]?) {
            let (f, p, _) = try nextFieldOrVarint()
            return (f, p)
        }

        mutating func nextFieldOrVarint() throws -> (UInt64, [UInt8]?, UInt64?) {
            let tag = try readVarint()
            let field = tag >> 3
            switch tag & 7 {
            case 0: return (field, nil, try readVarint())
            case 1: try skip(8); return (field, nil, nil)
            case 5: try skip(4); return (field, nil, nil)
            case 2:
                let len = Int(try readVarint())
                guard pos + len <= bytes.count else { throw DatasetError.malformedRecord("truncated field") }
                defer { pos += len }
                return (field, Array(bytes[pos..<pos + len]), nil)
            default: throw DatasetError.malformedRecord("unsupported wire type")
            }
        }

        private mutating func skip(_ n: Int) throws {
            guard pos + n <= bytes.count else { throw DatasetError.malformedRecord("truncated field") }
            pos += n
        }
    }
}

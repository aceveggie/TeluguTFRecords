import XCTest
@testable import TeluguTFRecords

final class TeluguTFRecordsTests: XCTestCase {
    private var repoRoot: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    func testCRC32CKnownValue() {
        XCTAssertEqual(CRC32C.checksum(Array("123456789".utf8)), 0xE306_9283)
    }

    func testRoundTrip() throws {
        let samples = [
            TeluguSample(width: 2, height: 3, pixels: [0, 1, 2, 3, 4, 255], label: 7),
            TeluguSample(width: 2, height: 3, pixels: [9, 8, 7, 6, 5, 4], label: 15),
        ]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("rt-\(UUID()).tfrecords")
        defer { try? FileManager.default.removeItem(at: url) }
        try TFRecordIO.write(samples, to: url)
        XCTAssertEqual(try TFRecordIO.read(from: url), samples)
    }

    func testCorruptionDetected() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("bad-\(UUID()).tfrecords")
        defer { try? FileManager.default.removeItem(at: url) }
        try TFRecordIO.write([TeluguSample(width: 1, height: 1, pixels: [1], label: 0)], to: url)
        var data = try Data(contentsOf: url)
        data[14] ^= 0xFF
        try data.write(to: url)
        XCTAssertThrowsError(try TFRecordIO.read(from: url))
    }

    /// The shipped files were written by the original TensorFlow tooling, so this checks wire compatibility.
    func testReadsExistingTestRecords() throws {
        let tf = try TFRecordIO.read(from: repoRoot.appendingPathComponent("Telugu_MNIST_Test.tfrecords"))
        let idx = try IdxDataset.load(
            imagesURL: repoRoot.appendingPathComponent("t10k-images-idx3-ubyte"),
            labelsURL: repoRoot.appendingPathComponent("t10k-labels-idx1-ubyte"))
        XCTAssertFalse(tf.isEmpty)
        XCTAssertEqual(tf.count, idx.count)
        XCTAssertEqual(tf.first?.width, 50)
        XCTAssertEqual(tf.map(\.label), idx.map(\.label))
        XCTAssertNotNil(tf.first?.character)
    }
}

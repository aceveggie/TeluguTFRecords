import Foundation

/// Maps the dataset's class labels (0...15) to the Telugu vowel they represent.
public enum TeluguCharacters {
    public static let table: [UInt8: Character] = [
        0: "\u{0C61}", 1: "\u{0C60}", 2: "\u{0C0A}", 3: "\u{0C09}",
        4: "\u{0C08}", 5: "\u{0C07}", 6: "\u{0C06}", 7: "\u{0C05}",
        8: "\u{0C14}", 9: "\u{0C13}", 10: "\u{0C12}", 11: "\u{0C10}",
        12: "\u{0C0F}", 13: "\u{0C0E}", 14: "\u{0C0C}", 15: "\u{0C0B}",
    ]

    public static func character(for label: UInt8) -> Character? { table[label] }
}

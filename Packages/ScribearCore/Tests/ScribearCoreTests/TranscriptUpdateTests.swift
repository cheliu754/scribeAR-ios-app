import XCTest
@testable import ScribearCore

final class TranscriptUpdateTests: XCTestCase {
    func testRevisedWordsAreReplacedNotRepeated() {
        var update = TranscriptUpdate()
        for guess in ["the cell", "The cell membrane", "The cell's membrane is"] { update.tentative = guess }
        XCTAssertEqual(update.text, "The cell's membrane is")
        update.commit("The cell's membrane is thin.")
        update.tentative = "it bends"
        update.tentative = "It bends easily"
        XCTAssertEqual(update.committed, "The cell's membrane is thin.")
        XCTAssertEqual(update.text, "The cell's membrane is thin. It bends easily")
    }

    func testEmptyCommitKeepsTextAndClearsTheGuess() {
        var update = TranscriptUpdate()
        update.commit(" First. ")
        update.tentative = "noise"
        update.commit("")
        XCTAssertEqual(update.text, "First.")
    }
}

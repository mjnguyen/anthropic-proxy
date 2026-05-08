#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif
import Testing
@testable import App

// MARK: - Helpers

private func json(_ string: String) throws -> [String: JSONValue] {
    try JSONDecoder().decode([String: JSONValue].self, from: Data(string.utf8))
}

private func decodeSSELine(_ line: String) throws -> ChatCompletionResponse {
    let prefix = "data: "
    guard line.hasPrefix(prefix) else {
        throw TestHelperError(message: "Line does not start with 'data: ': \(line)")
    }
    let jsonString = String(line.dropFirst(prefix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
    return try JSONDecoder().decode(ChatCompletionResponse.self, from: Data(jsonString.utf8))
}

private struct TestHelperError: Error {
    let message: String
}

// MARK: - Converse streaming event builders

private func messageStartEvent() -> [String: JSONValue] {
    ["messageStart": .object(["role": .string("assistant")])]
}

private func contentBlockDeltaEvent(text: String) -> [String: JSONValue] {
    ["contentBlockDelta": .object([
        "contentBlockIndex": .number(0),
        "delta": .object(["text": .string(text)]),
    ])]
}

private func contentBlockStartTextEvent() -> [String: JSONValue] {
    ["contentBlockStart": .object([
        "contentBlockIndex": .number(0),
        "start": .object([:]),
    ])]
}

private func contentBlockStopEvent() -> [String: JSONValue] {
    ["contentBlockStop": .object(["contentBlockIndex": .number(0)])]
}

private func messageStopEvent(stopReason: String = "end_turn") -> [String: JSONValue] {
    ["messageStop": .object(["stopReason": .string(stopReason)])]
}

private func metadataEvent(inputTokens: Int, outputTokens: Int) -> [String: JSONValue] {
    ["metadata": .object([
        "usage": .object([
            "inputTokens": .number(Double(inputTokens)),
            "outputTokens": .number(Double(outputTokens)),
            "totalTokens": .number(Double(inputTokens + outputTokens)),
        ]),
    ])]
}

// MARK: - Tests

@Suite("OpenAISSEEncoder Tests")
struct OpenAISSEEncoderTests {

    private let testModel = "claude-sonnet-4-5-20250514"

    // MARK: - testMessageStartChunk

    @Test("messageStart produces SSE chunk with role=assistant, empty content, chatcmpl- prefix")
    func testMessageStartChunk() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: false)
        var state = StreamState()

        let lines = encoder.encode(messageStartEvent(), state: &state)
        #expect(lines.count == 1)

        let response = try decodeSSELine(lines[0])
        #expect(response.object == "chat.completion.chunk")
        #expect(response.id.hasPrefix("chatcmpl-"))
        #expect(response.model == testModel)
        #expect(response.choices.count == 1)
        #expect(response.choices[0].delta?.role == "assistant")
        #expect(response.choices[0].delta?.content == .string(""))
        #expect(response.choices[0].finishReason == nil)
    }

    // MARK: - testTextDeltaChunk

    @Test("contentBlockDelta with text produces SSE chunk containing the text")
    func testTextDeltaChunk() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: false)
        var state = StreamState()

        _ = encoder.encode(messageStartEvent(), state: &state)

        let lines = encoder.encode(contentBlockDeltaEvent(text: "Hello world"), state: &state)
        #expect(lines.count == 1)

        let response = try decodeSSELine(lines[0])
        #expect(response.choices[0].delta?.role == "assistant")
        #expect(response.choices[0].delta?.content == .string("Hello world"))
    }

    // MARK: - testFinishReasonChunk

    @Test("messageStop with end_turn produces SSE chunk with finish_reason=stop")
    func testFinishReasonChunk() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: false)
        var state = StreamState()

        _ = encoder.encode(messageStartEvent(), state: &state)

        // includeUsage=false → messageStop emits finish chunk + [DONE]
        let lines = encoder.encode(messageStopEvent(stopReason: "end_turn"), state: &state)
        #expect(lines.count == 2)

        let response = try decodeSSELine(lines[0])
        #expect(response.choices[0].finishReason == "stop")
        #expect(lines[1] == "data: [DONE]\n\n")
    }

    // MARK: - testUsageChunk

    @Test("metadata after messageStop with includeUsage emits usage chunk then data: [DONE]")
    func testUsageChunk() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: true)
        var state = StreamState()

        _ = encoder.encode(messageStartEvent(), state: &state)
        // messageStop with includeUsage=true → only finish chunk, no [DONE] yet
        let stopLines = encoder.encode(messageStopEvent(), state: &state)
        #expect(stopLines.count == 1)

        // metadata → usage chunk + [DONE]
        let metaLines = encoder.encode(metadataEvent(inputTokens: 50, outputTokens: 25), state: &state)
        #expect(metaLines.count == 2)

        let usageResponse = try decodeSSELine(metaLines[0])
        let usage = try #require(usageResponse.usage)
        #expect(usage.promptTokens == 50)
        #expect(usage.completionTokens == 25)
        #expect(usage.totalTokens == 75)
        #expect(usageResponse.choices.isEmpty)
        #expect(metaLines[1] == "data: [DONE]\n\n")
    }

    // MARK: - testDoneSignalWithoutUsage

    @Test("messageStop with includeUsage=false emits finish chunk and data: [DONE] immediately")
    func testDoneSignalWithoutUsage() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: false)
        var state = StreamState()

        _ = encoder.encode(messageStartEvent(), state: &state)

        let lines = encoder.encode(messageStopEvent(), state: &state)
        #expect(lines.count == 2)
        #expect(lines[1] == "data: [DONE]\n\n")
    }

    // MARK: - testFullStreamSequence

    @Test("Full stream sequence produces correct SSE output end-to-end")
    func testFullStreamSequence() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: true)
        var state = StreamState()
        var allLines: [String] = []

        // 1. messageStart
        allLines += encoder.encode(messageStartEvent(), state: &state)

        // 2. contentBlockStart (text — no output)
        allLines += encoder.encode(contentBlockStartTextEvent(), state: &state)

        // 3. text deltas
        allLines += encoder.encode(contentBlockDeltaEvent(text: "Hey"), state: &state)
        allLines += encoder.encode(contentBlockDeltaEvent(text: "! I'm doing great"), state: &state)
        allLines += encoder.encode(contentBlockDeltaEvent(text: ", thanks for asking."), state: &state)

        // 4. contentBlockStop
        allLines += encoder.encode(contentBlockStopEvent(), state: &state)

        // 5. messageStop
        allLines += encoder.encode(messageStopEvent(stopReason: "end_turn"), state: &state)

        // 6. metadata
        allLines += encoder.encode(metadataEvent(inputTokens: 100, outputTokens: 15), state: &state)

        let nonEmpty = allLines.filter { !$0.isEmpty }

        let firstChunk = try decodeSSELine(nonEmpty[0])
        #expect(firstChunk.choices[0].delta?.role == "assistant")
        #expect(firstChunk.choices[0].delta?.content == .string(""))

        let delta1 = try decodeSSELine(nonEmpty[1])
        #expect(delta1.choices[0].delta?.content == .string("Hey"))

        let delta2 = try decodeSSELine(nonEmpty[2])
        #expect(delta2.choices[0].delta?.content == .string("! I'm doing great"))

        let delta3 = try decodeSSELine(nonEmpty[3])
        #expect(delta3.choices[0].delta?.content == .string(", thanks for asking."))

        let finishChunk = try decodeSSELine(nonEmpty[4])
        #expect(finishChunk.choices[0].finishReason == "stop")

        let usageChunk = try decodeSSELine(nonEmpty[5])
        let usage = try #require(usageChunk.usage)
        #expect(usage.promptTokens == 100)
        #expect(usage.completionTokens == 15)
        #expect(usage.totalTokens == 115)
        #expect(usageChunk.choices.isEmpty)

        #expect(nonEmpty.last == "data: [DONE]\n\n")

        let dataLines = nonEmpty.filter { $0 != "data: [DONE]\n\n" }
        let decoded = try dataLines.map { try decodeSSELine($0) }
        let ids = Set(decoded.map(\.id))
        let models = Set(decoded.map(\.model))
        let createdValues = Set(decoded.map(\.created))
        #expect(ids.count == 1)
        #expect(models.count == 1)
        #expect(createdValues.count == 1)
        #expect(models.first == testModel)
    }

    // MARK: - testToolUseStreamingLifecycle

    @Test("Tool use streaming lifecycle produces correct SSE chunks")
    func testToolUseStreamingLifecycle() throws {
        let encoder = OpenAISSEEncoder(originalModel: testModel, includeUsage: true)
        var state = StreamState()

        // 1. messageStart
        let startLines = encoder.encode(messageStartEvent(), state: &state)
        #expect(startLines.count == 1)

        // 2. contentBlockStart (toolUse)
        let blockStart: [String: JSONValue] = ["contentBlockStart": .object([
            "contentBlockIndex": .number(0),
            "start": .object([
                "toolUse": .object([
                    "toolUseId": .string("toolu_1"),
                    "name": .string("search"),
                ]),
            ]),
        ])]
        let blockStartLines = encoder.encode(blockStart, state: &state)
        #expect(blockStartLines.count == 1)

        // 3. contentBlockDelta (tool input fragment)
        let delta1: [String: JSONValue] = ["contentBlockDelta": .object([
            "contentBlockIndex": .number(0),
            "delta": .object(["toolUse": .object(["input": .string("{\"q\":")])]),
        ])]
        let delta1Lines = encoder.encode(delta1, state: &state)
        #expect(delta1Lines.count == 1)

        // 4. contentBlockDelta (second fragment)
        let delta2: [String: JSONValue] = ["contentBlockDelta": .object([
            "contentBlockIndex": .number(0),
            "delta": .object(["toolUse": .object(["input": .string("\"cats\"}")])]),
        ])]
        let delta2Lines = encoder.encode(delta2, state: &state)
        #expect(delta2Lines.count == 1)

        // 5. contentBlockStop
        let blockStopLines = encoder.encode(contentBlockStopEvent(), state: &state)
        #expect(blockStopLines.isEmpty)
        #expect(state.toolCallIndex == 1)

        // 6. messageStop
        let stopLines = encoder.encode(messageStopEvent(stopReason: "tool_use"), state: &state)
        // includeUsage=true → only finish chunk, no [DONE] yet
        #expect(stopLines.count == 1)
        let stopChunk = try decodeSSELine(stopLines[0])
        #expect(stopChunk.choices[0].finishReason == "tool_calls")

        // 7. metadata → usage + [DONE]
        let metaLines = encoder.encode(metadataEvent(inputTokens: 10, outputTokens: 15), state: &state)
        #expect(metaLines.count == 2)
        #expect(metaLines[1] == "data: [DONE]\n\n")
    }
}

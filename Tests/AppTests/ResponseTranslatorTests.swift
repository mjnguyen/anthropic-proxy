#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif
import Testing
@testable import App

@Suite("ResponseTranslator Tests")
struct ResponseTranslatorTests {

    // MARK: - Helpers

    private func makeConverseResponse(
        text: String = "Hello, world!",
        stopReason: String = "end_turn",
        inputTokens: Int = 10,
        outputTokens: Int = 20
    ) -> ConverseResponse {
        ConverseResponse(
            output: ConverseOutput(
                message: ConverseMessage(
                    role: "assistant",
                    content: [.text(text)]
                )
            ),
            stopReason: stopReason,
            usage: ConverseUsage(
                inputTokens: inputTokens,
                outputTokens: outputTokens,
                totalTokens: inputTokens + outputTokens
            )
        )
    }

    // MARK: - Basic Text Response

    @Test("Basic text response translated to OpenAI format")
    func testBasicTextResponse() throws {
        let result = ResponseTranslator().translate(
            makeConverseResponse(text: "Hello, world!", stopReason: "end_turn"),
            originalModel: "claude-sonnet-4-5-20250514"
        )

        #expect(result.object == "chat.completion")
        #expect(result.id.hasPrefix("chatcmpl-"))
        #expect(result.choices.count == 1)
        #expect(result.choices[0].message?.content == .string("Hello, world!"))
        #expect(result.choices[0].message?.role == "assistant")
        #expect(result.choices[0].finishReason == "stop")
    }

    // MARK: - Original Model Echoed

    @Test("Original model name echoed in response")
    func testOriginalModelEchoed() throws {
        let result = ResponseTranslator().translate(
            makeConverseResponse(),
            originalModel: "anthropic/claude-sonnet-4-5-20250514"
        )
        #expect(result.model == "anthropic/claude-sonnet-4-5-20250514")
    }

    // MARK: - Finish Reason Mapping

    @Test("All finish reasons mapped correctly")
    func testFinishReasonMapping() {
        #expect(ResponseTranslator().mapFinishReason("end_turn") == "stop")
        #expect(ResponseTranslator().mapFinishReason("max_tokens") == "length")
        #expect(ResponseTranslator().mapFinishReason("tool_use") == "tool_calls")
        #expect(ResponseTranslator().mapFinishReason("stop_sequence") == "stop")
        #expect(ResponseTranslator().mapFinishReason(nil) == nil)
    }

    // MARK: - Tool Use Response

    @Test("Tool use content blocks translated to OpenAI tool_calls")
    func testToolUseResponse() throws {
        let toolInput: JSONValue = .object(["query": .string("weather in SF")])

        let response = ConverseResponse(
            output: ConverseOutput(
                message: ConverseMessage(
                    role: "assistant",
                    content: [
                        .toolUse(ConverseToolUse(
                            toolUseId: "toolu_01",
                            name: "get_weather",
                            input: toolInput
                        ))
                    ]
                )
            ),
            stopReason: "tool_use",
            usage: nil
        )

        let result = ResponseTranslator().translate(response, originalModel: "claude-sonnet-4-5-20250514")

        let toolCalls = try #require(result.choices[0].message?.toolCalls)
        #expect(toolCalls.count == 1)
        #expect(toolCalls[0].id == "toolu_01")
        #expect(toolCalls[0].type == "function")
        #expect(toolCalls[0].function.name == "get_weather")

        let argsData = try #require(toolCalls[0].function.arguments.data(using: .utf8))
        let parsed = try JSONDecoder().decode(JSONValue.self, from: argsData)
        #expect(parsed == toolInput)
    }

    // MARK: - Usage Translation

    @Test("Converse usage translated to OpenAI usage format")
    func testUsageTranslation() throws {
        let result = ResponseTranslator().translate(
            makeConverseResponse(inputTokens: 42, outputTokens: 58),
            originalModel: "claude-sonnet-4-5-20250514"
        )

        let usage = try #require(result.usage)
        #expect(usage.promptTokens == 42)
        #expect(usage.completionTokens == 58)
        #expect(usage.totalTokens == 100)
    }

    // MARK: - Mixed Content Blocks

    @Test("Mixed text and tool_use blocks: text in content, tools in tool_calls")
    func testMixedContentBlocks() throws {
        let toolInput: JSONValue = .object(["city": .string("London")])

        let response = ConverseResponse(
            output: ConverseOutput(
                message: ConverseMessage(
                    role: "assistant",
                    content: [
                        .text("Let me check "),
                        .text("the weather."),
                        .toolUse(ConverseToolUse(
                            toolUseId: "toolu_02",
                            name: "weather",
                            input: toolInput
                        ))
                    ]
                )
            ),
            stopReason: "tool_use",
            usage: nil
        )

        let result = ResponseTranslator().translate(response, originalModel: "claude-sonnet-4-5-20250514")

        #expect(result.choices[0].message?.content == .string("Let me check the weather."))

        let toolCalls = try #require(result.choices[0].message?.toolCalls)
        #expect(toolCalls.count == 1)
        #expect(toolCalls[0].function.name == "weather")
    }
}

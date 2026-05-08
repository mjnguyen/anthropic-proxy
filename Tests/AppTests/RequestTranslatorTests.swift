#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif
import Testing
@testable import App

private func json(_ string: String) throws -> [String: JSONValue] {
    try JSONDecoder().decode([String: JSONValue].self, from: Data(string.utf8))
}

private let defaultBedrockModelId = "anthropic.claude-sonnet-4-5-20250514-v1:0"

@Suite("RequestTranslator Tests")
struct RequestTranslatorTests {

    // MARK: - Basic Translation

    @Test("Basic translation: model, messages, stream flag")
    func testBasicTranslation() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        #expect(result.bedrockPath.contains("anthropic.claude-sonnet-4-5-20250514-v1:0"))
        #expect(result.bedrockPath.hasSuffix("/converse-stream"))
        #expect(result.isStreaming == true)
        #expect(result.originalModel == "claude-sonnet-4-5-20250514")
    }

    // MARK: - System Message Extraction

    @Test("System messages extracted to Converse system blocks")
    func testSystemMessageExtraction() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"}
            ]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let system = try #require(result.converseBody.system)
        #expect(system.count == 1)
        #expect(system[0].text == "You are helpful.")
        #expect(result.converseBody.messages.count == 1)
        #expect(result.converseBody.messages[0].role == "user")
    }

    // MARK: - Multiple System Messages

    @Test("Multiple system messages become multiple Converse system blocks")
    func testMultipleSystemMessages() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [
                {"role": "system", "content": "First instruction."},
                {"role": "system", "content": "Second instruction."},
                {"role": "user", "content": "Hi"}
            ]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let system = try #require(result.converseBody.system)
        #expect(system.count == 2)
        #expect(system[0].text == "First instruction.")
        #expect(system[1].text == "Second instruction.")
    }

    // MARK: - Content Normalization

    @Test("String content normalized to Converse text block")
    func testContentNormalization() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let userMessage = result.converseBody.messages[0]
        #expect(userMessage.content == [ConverseContentBlock.text("Hello")])
    }

    // MARK: - Content Array Passthrough

    @Test("Array content passes through as Converse text blocks")
    func testContentArrayPassthrough() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
            ]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let userMessage = result.converseBody.messages[0]
        #expect(userMessage.content == [ConverseContentBlock.text("Hello")])
    }

    // MARK: - Anthropic Prefix Preserved

    @Test("anthropic/ prefix preserved in originalModel")
    func testAnthropicPrefixPreserved() throws {
        let request = try json("""
        {
            "model": "anthropic/claude-opus-4.6",
            "messages": [{"role": "user", "content": "Hello"}]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: "anthropic.claude-opus-4-6-v1:0")

        #expect(result.bedrockPath.contains("anthropic.claude-opus-4-6-v1:0"))
        #expect(result.originalModel == "anthropic/claude-opus-4.6")
    }

    // MARK: - Max Tokens

    @Test("Default max_tokens is 8192 when not specified")
    func testMaxTokensDefault() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.converseBody.inferenceConfig?.maxTokens == 8192)
    }

    @Test("Explicit max_tokens is passed through")
    func testMaxTokensPassthrough() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.converseBody.inferenceConfig?.maxTokens == 1024)
    }

    // MARK: - Stream Options

    @Test("stream_options.include_usage extracted to includeUsage")
    func testStreamOptionsExtracted() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.includeUsage == true)
    }

    // MARK: - Tool Translation

    @Test("OpenAI tools translated to Converse ToolConfig")
    func testToolTranslation() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Search for cats"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search the web",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The search query"}
                        }
                    }
                }
            }]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let toolConfig = try #require(result.converseBody.toolConfig)
        #expect(toolConfig.tools.count == 1)
        #expect(toolConfig.tools[0].toolSpec.name == "search")
        #expect(toolConfig.tools[0].toolSpec.description == "Search the web")
    }

    @Test("Empty tools array results in nil toolConfig")
    func testEmptyToolsOmitted() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": []
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.converseBody.toolConfig == nil)
    }

    // MARK: - Tool Choice Translation

    @Test("All tool_choice variants translated correctly")
    func testToolChoiceTranslation() throws {
        let base = """
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {"name": "myTool", "description": "A tool", "parameters": {"type": "object"}}}],
        """

        let autoResult = try RequestTranslator().translate(
            json(base + #""tool_choice": "auto"}"#), bedrockModelId: defaultBedrockModelId)
        #expect(autoResult.converseBody.toolConfig?.toolChoice == .auto)

        let noneResult = try RequestTranslator().translate(
            json(base + #""tool_choice": "none"}"#), bedrockModelId: defaultBedrockModelId)
        #expect(noneResult.converseBody.toolConfig?.toolChoice == nil)

        let requiredResult = try RequestTranslator().translate(
            json(base + #""tool_choice": "required"}"#), bedrockModelId: defaultBedrockModelId)
        #expect(requiredResult.converseBody.toolConfig?.toolChoice == .any)

        let fnResult = try RequestTranslator().translate(
            json(base + #""tool_choice": {"type": "function", "function": {"name": "myTool"}}}"#),
            bedrockModelId: defaultBedrockModelId)
        #expect(fnResult.converseBody.toolConfig?.toolChoice == .specific(name: "myTool"))
    }

    // MARK: - Stop Sequences

    @Test("stop values translated to Converse stopSequences")
    func testStopToStopSequences() throws {
        let stringResult = try RequestTranslator().translate(json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "stop": "END"
        }
        """), bedrockModelId: defaultBedrockModelId)
        #expect(stringResult.converseBody.inferenceConfig?.stopSequences == ["END"])

        let arrayResult = try RequestTranslator().translate(json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "stop": ["END", "STOP"]
        }
        """), bedrockModelId: defaultBedrockModelId)
        #expect(arrayResult.converseBody.inferenceConfig?.stopSequences == ["END", "STOP"])
    }

    // MARK: - Non-Streaming Path

    @Test("Non-streaming request uses /converse path")
    func testNonStreamingPath() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": false
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        #expect(result.bedrockPath.hasSuffix("/converse"))
        #expect(!result.bedrockPath.contains("converse-stream"))
        #expect(result.isStreaming == false)
    }

    // MARK: - Unknown Fields Ignored

    @Test("Unknown fields in request are silently ignored")
    func testUnknownFieldsIgnored() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "high",
            "metadata": {"user_id": "abc123"},
            "some_future_field": 42
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.converseBody.messages.count == 1)
        #expect(result.originalModel == "claude-sonnet-4-5-20250514")
    }

    // MARK: - Tool Result Merging

    @Test("Adjacent tool results merged into single user message")
    func testAdjacentToolResultsMerged() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [
                {"role": "user", "content": "Call both tools"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\\"q\\":\\"cats\\"}"}},
                        {"id": "call_2", "type": "function", "function": {"name": "weather", "arguments": "{\\"city\\":\\"Paris\\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Found cats"},
                {"role": "tool", "tool_call_id": "call_2", "content": "Sunny 25C"}
            ]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        #expect(result.converseBody.messages.count == 3)
        let lastMessage = result.converseBody.messages[2]
        #expect(lastMessage.role == "user")
        #expect(lastMessage.content.count == 2)

        guard case .toolResult(let first) = lastMessage.content[0] else {
            Issue.record("Expected first block to be toolResult")
            return
        }
        #expect(first.toolUseId == "call_1")

        guard case .toolResult(let second) = lastMessage.content[1] else {
            Issue.record("Expected second block to be toolResult")
            return
        }
        #expect(second.toolUseId == "call_2")
    }

    // MARK: - Assistant Text + Tool Calls

    @Test("Assistant message with text and tool calls produces both block types")
    func testAssistantTextAndToolCalls() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [
                {"role": "user", "content": "Help me"},
                {
                    "role": "assistant",
                    "content": "Let me search for that",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\\"q\\":\\"help\\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Results here"},
                {"role": "user", "content": "Thanks"}
            ]
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)

        let assistantMessage = result.converseBody.messages[1]
        var hasText = false
        var hasToolUse = false
        for block in assistantMessage.content {
            switch block {
            case .text(let t):
                if t == "Let me search for that" { hasText = true }
            case .toolUse(let tu):
                if tu.name == "search" { hasToolUse = true }
            default:
                break
            }
        }
        #expect(hasText, "Expected a text block with 'Let me search for that'")
        #expect(hasToolUse, "Expected a toolUse block with name 'search'")
    }

    // MARK: - max_completion_tokens Fallback

    @Test("max_completion_tokens used when max_tokens absent")
    func testMaxCompletionTokensFallback() throws {
        let request = try json("""
        {
            "model": "claude-sonnet-4-5-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_completion_tokens": 2048
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: defaultBedrockModelId)
        #expect(result.converseBody.inferenceConfig?.maxTokens == 2048)
    }
}

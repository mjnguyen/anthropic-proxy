#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif

// MARK: - Translation Output

struct RequestTranslation: Sendable {
    var bedrockPath: String
    var converseBody: ConverseRequest
    var isStreaming: Bool
    var includeUsage: Bool
    var originalModel: String
}

// MARK: - Errors

enum TranslationError: Error {
    case missingFunctionDefinition(toolIndex: Int)
}

// MARK: - Translator

struct RequestTranslator: Sendable {

    func translate(
        _ request: [String: JSONValue],
        bedrockModelId: String
    ) throws -> RequestTranslation {

        let originalModel = request["model"]?.stringValue ?? ""
        let messagesArray = request["messages"]?.arrayValue ?? []

        let isStreaming = request["stream"]?.boolValue ?? false
        let includeUsage = request["stream_options"]?["include_usage"]?.boolValue ?? false

        // System messages → Converse system blocks
        let systemBlocks: [ConverseSystemBlock] = messagesArray
            .filter { $0["role"]?.stringValue == "system" }
            .compactMap { extractTextFromContent($0["content"]).map { ConverseSystemBlock(text: $0) } }

        let nonSystemMessages = messagesArray.filter { $0["role"]?.stringValue != "system" }
        let converseMessages = try translateMessages(nonSystemMessages)

        // Tools
        let toolConfig: ConverseToolConfig? = try {
            guard let toolsArray = request["tools"]?.arrayValue, !toolsArray.isEmpty else { return nil }
            let tools: [ConverseTool] = try toolsArray.enumerated().map { index, tool in
                guard let function = tool["function"] else {
                    throw TranslationError.missingFunctionDefinition(toolIndex: index)
                }
                let schema = function["parameters"] ?? .object(["type": .string("object")])
                return ConverseTool(
                    toolSpec: ConverseToolSpec(
                        name: function["name"]?.stringValue ?? "",
                        description: function["description"]?.stringValue,
                        inputSchema: ConverseInputSchema(json: schema)
                    )
                )
            }
            let choice: ConverseToolChoice? = request["tool_choice"].flatMap { c in
                if let s = c.stringValue {
                    switch s {
                    case "auto":     return .auto
                    case "required": return .any
                    default:         return nil
                    }
                }
                if let name = c["function"]?["name"]?.stringValue {
                    return .specific(name: name)
                }
                return nil
            }
            return ConverseToolConfig(tools: tools, toolChoice: choice)
        }()

        // Inference config
        let maxTokens = request["max_tokens"]?.intValue ?? request["max_completion_tokens"]?.intValue ?? 8192
        let inferenceConfig = ConverseInferenceConfig(
            maxTokens: maxTokens,
            temperature: request["temperature"]?.doubleValue,
            topP: request["top_p"]?.doubleValue,
            stopSequences: {
                if let s = request["stop"]?.stringValue { return [s] }
                return request["stop"]?.arrayValue?.compactMap(\.stringValue)
            }()
        )

        let action = isStreaming ? "converse-stream" : "converse"
        let bedrockPath = "/model/\(bedrockModelId)/\(action)"

        let body = ConverseRequest(
            messages: converseMessages,
            system: systemBlocks.isEmpty ? nil : systemBlocks,
            inferenceConfig: inferenceConfig,
            toolConfig: toolConfig
        )

        return RequestTranslation(
            bedrockPath: bedrockPath,
            converseBody: body,
            isStreaming: isStreaming,
            includeUsage: includeUsage,
            originalModel: originalModel
        )
    }

    // MARK: - Message Translation

    private func translateMessages(_ messages: [JSONValue]) throws -> [ConverseMessage] {
        var result: [ConverseMessage] = []

        for message in messages {
            let role = message["role"]?.stringValue ?? "user"

            switch role {
            case "user":
                result.append(translateUserMessage(message))

            case "assistant":
                result.append(translateAssistantMessage(message))

            case "tool":
                let id = message["tool_call_id"]?.stringValue ?? ""
                let text = extractTextFromContent(message["content"])
                let block = ConverseContentBlock.toolResult(ConverseToolResult(
                    toolUseId: id,
                    content: text.map { [ConverseTextContent(text: $0)] },
                    status: nil
                ))
                // Merge adjacent tool results into a single user message
                if let last = result.last, last.role == "user",
                   last.content.allSatisfy({ if case .toolResult = $0 { return true }; return false }) {
                    result[result.count - 1] = ConverseMessage(
                        role: "user",
                        content: last.content + [block]
                    )
                } else {
                    result.append(ConverseMessage(role: "user", content: [block]))
                }

            default:
                let content = translateContentToBlocks(message["content"])
                result.append(ConverseMessage(role: role, content: content))
            }
        }

        return result
    }

    private func translateUserMessage(_ message: JSONValue) -> ConverseMessage {
        ConverseMessage(role: "user", content: translateContentToBlocks(message["content"]))
    }

    private func translateAssistantMessage(_ message: JSONValue) -> ConverseMessage {
        var blocks: [ConverseContentBlock] = []

        let rawContent = message["content"]
        if let text = rawContent?.stringValue, !text.isEmpty {
            blocks.append(.text(text))
        } else if let parts = rawContent?.arrayValue {
            for part in parts {
                if part["type"]?.stringValue == "text", let t = part["text"]?.stringValue {
                    blocks.append(.text(t))
                }
            }
        }

        if let toolCalls = message["tool_calls"]?.arrayValue {
            for tc in toolCalls {
                let id = tc["id"]?.stringValue ?? ""
                let name = tc["function"]?["name"]?.stringValue ?? ""
                let args = tc["function"]?["arguments"]?.stringValue ?? "{}"
                blocks.append(.toolUse(ConverseToolUse(
                    toolUseId: id,
                    name: name,
                    input: parseJSONArguments(args)
                )))
            }
        }

        if blocks.isEmpty {
            blocks = [.text("")]
        }
        return ConverseMessage(role: "assistant", content: blocks)
    }

    // MARK: - Helpers

    private func translateContentToBlocks(_ content: JSONValue?) -> [ConverseContentBlock] {
        guard let content else { return [.text("")] }
        if let text = content.stringValue {
            return [.text(text)]
        }
        if let parts = content.arrayValue {
            let blocks: [ConverseContentBlock] = parts.compactMap { part in
                guard part["type"]?.stringValue == "text", let text = part["text"]?.stringValue else { return nil }
                return .text(text)
            }
            return blocks.isEmpty ? [.text("")] : blocks
        }
        return [.text("")]
    }

    private func extractTextFromContent(_ content: JSONValue?) -> String? {
        guard let content else { return nil }
        if let text = content.stringValue { return text }
        if let parts = content.arrayValue {
            let texts = parts.compactMap { $0["text"]?.stringValue }
            return texts.isEmpty ? nil : texts.joined(separator: "\n")
        }
        return nil
    }

    private func parseJSONArguments(_ jsonString: String) -> JSONValue {
        guard let data = jsonString.data(using: .utf8),
              let value = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            return .string(jsonString)
        }
        return value
    }
}

#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif

struct ResponseTranslator: Sendable {

    /// Translates a non-streaming Bedrock Converse response into an OpenAI-compatible ChatCompletionResponse.
    func translate(
        _ response: ConverseResponse,
        originalModel: String
    ) -> ChatCompletionResponse {
        let id = "chatcmpl-\(UUID().uuidString)"
        let blocks = response.output.message.content

        let textContent = extractText(from: blocks)
        let toolCalls = extractToolCalls(from: blocks)

        let message = ChatMessage(
            role: "assistant",
            content: textContent.map { .string($0) },
            toolCalls: toolCalls.isEmpty ? nil : toolCalls
        )

        let choice = Choice(
            index: 0,
            message: message,
            delta: nil,
            finishReason: mapFinishReason(response.stopReason)
        )

        let usage = response.usage.map {
            Usage(
                promptTokens: $0.inputTokens,
                completionTokens: $0.outputTokens,
                totalTokens: $0.totalTokens
            )
        }

        return ChatCompletionResponse(
            id: id,
            object: "chat.completion",
            created: Int(Date().timeIntervalSince1970),
            model: originalModel,
            choices: [choice],
            usage: usage
        )
    }

    func mapFinishReason(_ stopReason: String?) -> String? {
        guard let stopReason else { return nil }
        switch stopReason {
        case "end_turn":       return "stop"
        case "max_tokens":     return "length"
        case "tool_use":       return "tool_calls"
        case "stop_sequence":  return "stop"
        default:               return stopReason
        }
    }

    // MARK: - Private

    private func extractText(from blocks: [ConverseContentBlock]) -> String? {
        let texts = blocks.compactMap { block -> String? in
            if case .text(let t) = block { return t }
            return nil
        }
        guard !texts.isEmpty else { return nil }
        return texts.joined()
    }

    private func extractToolCalls(from blocks: [ConverseContentBlock]) -> [ToolCall] {
        blocks.compactMap { block -> ToolCall? in
            guard case .toolUse(let tu) = block else { return nil }
            return ToolCall(
                id: tu.toolUseId,
                type: "function",
                function: FunctionCall(
                    name: tu.name,
                    arguments: serializeJSONValue(tu.input)
                )
            )
        }
    }

    private func serializeJSONValue(_ value: JSONValue) -> String {
        guard let data = try? JSONEncoder().encode(value),
              let string = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return string
    }
}

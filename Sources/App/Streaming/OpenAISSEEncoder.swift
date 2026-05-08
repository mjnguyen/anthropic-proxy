#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif

struct StreamState: Sendable {
    var id: String = ""
    var model: String = ""
    var created: Int = 0
    var inputTokens: Int = 0
    var outputTokens: Int = 0
    var toolCallIndex: Int = 0
    var currentBlockIsToolUse: Bool = false
    var finished: Bool = false
}

struct OpenAISSEEncoder: Sendable {
    let originalModel: String
    let includeUsage: Bool

    var doneSignal: String { "data: [DONE]\n\n" }

    /// Dispatches a Bedrock Converse streaming event.
    ///
    /// After EventStreamParser wraps Converse events, the dict is keyed by event type name:
    ///   {"messageStart":      {"role": "assistant"}}
    ///   {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId":"t1","name":"fn"}}}}
    ///   {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hi"}}}
    ///   {"contentBlockStop":  {"contentBlockIndex": 0}}
    ///   {"messageStop":       {"stopReason": "end_turn"}}
    ///   {"metadata":          {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}}
    func encode(_ event: [String: JSONValue], state: inout StreamState) -> [String] {
        if let inner = event["messageStart"] {
            return encodeMessageStart(inner, state: &state)
        }
        if let inner = event["contentBlockStart"] {
            return encodeContentBlockStart(inner, state: &state)
        }
        if let inner = event["contentBlockDelta"] {
            return encodeContentBlockDelta(inner, state: &state)
        }
        if event["contentBlockStop"] != nil {
            return encodeContentBlockStop(state: &state)
        }
        if let inner = event["messageStop"] {
            return encodeMessageStop(inner, state: &state)
        }
        if let inner = event["metadata"] {
            return encodeMetadata(inner, state: &state)
        }
        return []
    }

    // MARK: - Event Handlers

    private func encodeMessageStart(
        _ event: JSONValue,
        state: inout StreamState
    ) -> [String] {
        state.id = "chatcmpl-\(UUID().uuidString)"
        state.model = originalModel
        state.created = Int(Date().timeIntervalSince1970)

        let choice = Choice(
            index: 0,
            delta: ChatMessage(role: "assistant", content: .string("")),
            finishReason: nil
        )
        return [makeChunk(state: state, choices: [choice])]
    }

    private func encodeContentBlockStart(
        _ event: JSONValue,
        state: inout StreamState
    ) -> [String] {
        if let toolUse = event["start"]?["toolUse"] {
            state.currentBlockIsToolUse = true
            let id = toolUse["toolUseId"]?.stringValue ?? ""
            let name = toolUse["name"]?.stringValue ?? ""

            let streamingToolCall = StreamingToolCall(
                index: state.toolCallIndex,
                id: id,
                type: "function",
                function: StreamingFunctionCall(name: name, arguments: "")
            )
            let choice = Choice(
                index: 0,
                delta: ChatMessage(role: "assistant", streamingToolCalls: [streamingToolCall]),
                finishReason: nil
            )
            return [makeChunk(state: state, choices: [choice])]
        }

        state.currentBlockIsToolUse = false
        return []
    }

    private func encodeContentBlockDelta(
        _ event: JSONValue,
        state: inout StreamState
    ) -> [String] {
        let delta = event["delta"]

        if let text = delta?["text"]?.stringValue {
            let choice = Choice(
                index: 0,
                delta: ChatMessage(role: "assistant", content: .string(text)),
                finishReason: nil
            )
            return [makeChunk(state: state, choices: [choice])]
        }

        // Tool input streaming: delta.toolUse.input is a partial JSON string fragment
        if let json = delta?["toolUse"]?["input"]?.stringValue {
            let streamingToolCall = StreamingToolCall(
                index: state.toolCallIndex,
                function: StreamingFunctionCall(arguments: json)
            )
            let choice = Choice(
                index: 0,
                delta: ChatMessage(role: "assistant", streamingToolCalls: [streamingToolCall]),
                finishReason: nil
            )
            return [makeChunk(state: state, choices: [choice])]
        }

        return []
    }

    private func encodeContentBlockStop(state: inout StreamState) -> [String] {
        if state.currentBlockIsToolUse {
            state.toolCallIndex += 1
            state.currentBlockIsToolUse = false
        }
        return []
    }

    /// Handles `messageStop`: emits the finish_reason chunk.
    /// Usage arrives separately in `metadata`, so we emit [DONE] only after metadata (or immediately if includeUsage is false).
    private func encodeMessageStop(
        _ event: JSONValue,
        state: inout StreamState
    ) -> [String] {
        let stopReason = event["stopReason"]?.stringValue
        let finishReason = mapFinishReason(stopReason)

        let choice = Choice(
            index: 0,
            delta: ChatMessage(role: "assistant"),
            finishReason: finishReason
        )

        state.finished = true
        var lines = [makeChunk(state: state, choices: [choice])]

        if !includeUsage {
            lines.append(doneSignal)
        }
        return lines
    }

    /// Handles `metadata`: carries token usage after messageStop.
    private func encodeMetadata(
        _ event: JSONValue,
        state: inout StreamState
    ) -> [String] {
        if let usage = event["usage"] {
            state.inputTokens = usage["inputTokens"]?.intValue ?? state.inputTokens
            state.outputTokens = usage["outputTokens"]?.intValue ?? state.outputTokens
        }

        // Only emit here when includeUsage=true; otherwise [DONE] was already emitted by messageStop.
        guard state.finished, includeUsage else { return [] }

        let total = state.inputTokens + state.outputTokens
        let usage = Usage(
            promptTokens: state.inputTokens,
            completionTokens: state.outputTokens,
            totalTokens: total
        )
        return [makeChunk(state: state, choices: [], usage: usage), doneSignal]
    }

    // MARK: - Helpers

    private func mapFinishReason(_ stopReason: String?) -> String? {
        guard let stopReason else { return nil }
        switch stopReason {
        case "end_turn":       return "stop"
        case "max_tokens":     return "length"
        case "tool_use":       return "tool_calls"
        case "stop_sequence":  return "stop"
        default:               return stopReason
        }
    }

    private func makeChunk(
        state: StreamState,
        choices: [Choice],
        usage: Usage? = nil
    ) -> String {
        let chunk = ChatCompletionResponse(
            id: state.id,
            object: "chat.completion.chunk",
            created: state.created,
            model: state.model,
            choices: choices,
            usage: usage
        )
        guard let data = try? JSONEncoder().encode(chunk),
              let json = String(data: data, encoding: .utf8) else {
            return ""
        }
        return "data: \(json)\n\n"
    }
}

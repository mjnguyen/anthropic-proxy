#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif

// MARK: - Request

struct ConverseRequest: Codable, Sendable {
    var messages: [ConverseMessage]
    var system: [ConverseSystemBlock]?
    var inferenceConfig: ConverseInferenceConfig?
    var toolConfig: ConverseToolConfig?
}

struct ConverseMessage: Codable, Sendable, Equatable {
    var role: String
    var content: [ConverseContentBlock]
}

struct ConverseSystemBlock: Codable, Sendable, Equatable {
    var text: String
}

struct ConverseInferenceConfig: Codable, Sendable {
    var maxTokens: Int?
    var temperature: Double?
    var topP: Double?
    var stopSequences: [String]?
}

// MARK: - Content Blocks

enum ConverseContentBlock: Sendable, Equatable {
    case text(String)
    case toolUse(ConverseToolUse)
    case toolResult(ConverseToolResult)
}

extension ConverseContentBlock: Codable {
    private enum CodingKeys: String, CodingKey {
        case text, toolUse, toolResult
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let text = try c.decodeIfPresent(String.self, forKey: .text) {
            self = .text(text)
        } else if let tu = try c.decodeIfPresent(ConverseToolUse.self, forKey: .toolUse) {
            self = .toolUse(tu)
        } else if let tr = try c.decodeIfPresent(ConverseToolResult.self, forKey: .toolResult) {
            self = .toolResult(tr)
        } else {
            self = .text("")
        }
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .text(let t):    try c.encode(t, forKey: .text)
        case .toolUse(let u): try c.encode(u, forKey: .toolUse)
        case .toolResult(let r): try c.encode(r, forKey: .toolResult)
        }
    }
}

struct ConverseToolUse: Codable, Sendable, Equatable {
    var toolUseId: String
    var name: String
    var input: JSONValue
}

struct ConverseToolResult: Codable, Sendable, Equatable {
    var toolUseId: String
    var content: [ConverseTextContent]?
    var status: String?
}

struct ConverseTextContent: Codable, Sendable, Equatable {
    var text: String
}

// MARK: - Tool Config

struct ConverseToolConfig: Codable, Sendable {
    var tools: [ConverseTool]
    var toolChoice: ConverseToolChoice?
}

struct ConverseTool: Codable, Sendable {
    var toolSpec: ConverseToolSpec
}

struct ConverseToolSpec: Codable, Sendable {
    var name: String
    var description: String?
    var inputSchema: ConverseInputSchema
}

struct ConverseInputSchema: Codable, Sendable {
    var json: JSONValue
}

enum ConverseToolChoice: Sendable, Equatable {
    case auto
    case any
    case specific(name: String)
}

extension ConverseToolChoice: Codable {
    private struct Named: Codable { var name: String }
    private enum CodingKeys: String, CodingKey { case auto, any, tool }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if (try? c.decode([String: String].self, forKey: .auto)) != nil {
            self = .auto
        } else if (try? c.decode([String: String].self, forKey: .any)) != nil {
            self = .any
        } else {
            let n = try c.decode(Named.self, forKey: .tool)
            self = .specific(name: n.name)
        }
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .auto:             try c.encode([String: String](), forKey: .auto)
        case .any:              try c.encode([String: String](), forKey: .any)
        case .specific(let n):  try c.encode(Named(name: n), forKey: .tool)
        }
    }
}

// MARK: - Response (non-streaming)

struct ConverseResponse: Codable, Sendable {
    var output: ConverseOutput
    var stopReason: String?
    var usage: ConverseUsage?
}

struct ConverseOutput: Codable, Sendable {
    var message: ConverseMessage
}

struct ConverseUsage: Codable, Sendable {
    var inputTokens: Int
    var outputTokens: Int
    var totalTokens: Int
}

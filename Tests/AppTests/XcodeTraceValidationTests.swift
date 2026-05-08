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

@Suite("XcodeTraceValidation Tests")
struct XcodeTraceValidationTests {

    @Test("Xcode trace request translated correctly end-to-end")
    func testXcodeRequestTranslation() throws {
        let request = try json("""
        {
            "model": "anthropic/claude-opus-4.6",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant integrated into Xcode."},
                {"role": "user", "content": [{"type": "text", "text": "Explain this code."}]}
            ],
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": []
        }
        """)

        let result = try RequestTranslator().translate(request, bedrockModelId: "anthropic.claude-opus-4-6-v1:0")

        // System blocks
        let system = try #require(result.converseBody.system)
        #expect(system.count == 1)
        #expect(system[0].text == "You are a helpful coding assistant integrated into Xcode.")

        // Messages (system filtered out)
        #expect(result.converseBody.messages.count == 1)
        let userMessage = result.converseBody.messages[0]
        #expect(userMessage.role == "user")
        #expect(userMessage.content == [ConverseContentBlock.text("Explain this code.")])

        // Inference config defaults
        #expect(result.converseBody.inferenceConfig?.maxTokens == 8192)

        // Empty tools → no toolConfig
        #expect(result.converseBody.toolConfig == nil)

        // Path
        #expect(result.bedrockPath.contains("anthropic.claude-opus-4-6-v1:0"))
        #expect(result.isStreaming == true)
        #expect(result.bedrockPath.hasSuffix("/converse-stream"))
        #expect(result.includeUsage == true)
        #expect(result.originalModel == "anthropic/claude-opus-4.6")
    }
}

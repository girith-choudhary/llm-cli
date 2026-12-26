/// Hexagonal port: streaming chat completion backed by the local server.
public protocol InferenceService: Sendable {
    func stream(
        messages: [ChatMessage],
        model: ModelDescriptor
    ) -> AsyncThrowingStream<String, Error>
}

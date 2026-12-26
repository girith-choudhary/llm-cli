import Foundation

/// Where the local `llm-cli serve` backend listens.
public struct BackendConfiguration: Equatable, Sendable {
    public static let `default` = BackendConfiguration(host: "127.0.0.1", port: 1234)

    public let host: String
    public let port: Int

    public init(host: String, port: Int) {
        self.host = host
        self.port = port
    }

    public var baseURL: URL {
        URL(string: "http://\(host):\(port)")!
    }

    public var modelsURL: URL {
        baseURL.appending(path: "v1/models")
    }

    public var chatCompletionsURL: URL {
        baseURL.appending(path: "v1/chat/completions")
    }
}

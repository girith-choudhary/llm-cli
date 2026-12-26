import Testing
import Core

@Suite("BackendConfiguration")
struct BackendConfigurationTests {
    @Test func buildsOpenAICompatibleURLs() {
        let config = BackendConfiguration(host: "127.0.0.1", port: 1234)

        #expect(config.baseURL.absoluteString == "http://127.0.0.1:1234")
        #expect(config.modelsURL.absoluteString == "http://127.0.0.1:1234/v1/models")
        #expect(config.chatCompletionsURL.absoluteString == "http://127.0.0.1:1234/v1/chat/completions")
    }

    @Test func reportsServerRunningState() {
        #expect(ServerStatus.stopped.isRunning == false)
        #expect(ServerStatus.starting.isRunning == false)
        #expect(ServerStatus.running(port: 1234).isRunning == true)
        #expect(ServerStatus.failed("boom").isRunning == false)
    }
}

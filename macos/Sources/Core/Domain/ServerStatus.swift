public enum ServerStatus: Equatable, Sendable {
    case stopped
    case starting
    case running(port: Int)
    case failed(String)

    public var isRunning: Bool {
        if case .running = self { return true }
        return false
    }
}

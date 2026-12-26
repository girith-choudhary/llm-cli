import Foundation

/// A model known to the app, either installed on disk or available remotely.
public struct ModelDescriptor: Identifiable, Hashable, Sendable, Codable {
    public let id: String
    public let name: String
    public let architecture: String
    public let localPath: String

    public init(id: String, name: String, architecture: String, localPath: String) {
        self.id = id
        self.name = name
        self.architecture = architecture
        self.localPath = localPath
    }
}

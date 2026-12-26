/// Hexagonal port: the app reads the model catalog from the Go backend
/// instead of touching the filesystem or engine binaries directly.
public protocol ModelCatalog: Sendable {
    func localModels() async throws -> [ModelDescriptor]
}

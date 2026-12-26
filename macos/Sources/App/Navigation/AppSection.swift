enum AppSection: String, CaseIterable, Identifiable, Hashable {
    case models
    case inference
    case agents

    var id: String { rawValue }

    var title: String {
        switch self {
        case .models: "Models"
        case .inference: "Inference"
        case .agents: "Agents"
        }
    }

    var systemImage: String {
        switch self {
        case .models: "shippingbox"
        case .inference: "bolt"
        case .agents: "person.2"
        }
    }
}

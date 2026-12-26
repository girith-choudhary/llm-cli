import Design
import SwiftUI

struct ModelsScreen: View {
    private let models = [
        ModelSummary(
            id: "inkling-mini",
            name: "Inkling Mini",
            provider: "Thinking Machines",
            size: "3B",
            architecture: "Inkling",
            quantization: "Q4_K_M",
            context: "32K",
            logo: "thinking-machines"
        ),
        ModelSummary(
            id: "glimmer-1.5",
            name: "Glimmer 1.5",
            provider: "Meta",
            size: "7B",
            architecture: "Glimmer",
            quantization: "Q5_K_M",
            context: "128K",
            logo: "meta"
        ),
        ModelSummary(
            id: "glm-ocr",
            name: "GLM OCR",
            provider: "Z.ai",
            size: "1.3B",
            architecture: "GLM-OCR",
            quantization: "Q4_K_M",
            context: "128K",
            logo: "zai"
        ),
    ]

    var body: some View {
        AccordionList(
            items: models,
            title: { $0.name },
            subtitle: { "\($0.provider) · \($0.size) · \($0.quantization)" },
            icon: { .asset(name: $0.logo, bundle: .module) },
            trailing: { _ in .button(title: "Download", action: {}) }
        ) { model in
            VStack(spacing: Spacing.sm) {
                AccordionDetailRow("Architecture", value: model.architecture)
                AccordionDetailRow("Context", value: model.context)
            }
        }
    }
}

private struct ModelSummary: Identifiable {
    let id: String
    let name: String
    let provider: String
    let size: String
    let architecture: String
    let quantization: String
    let context: String
    let logo: String
}

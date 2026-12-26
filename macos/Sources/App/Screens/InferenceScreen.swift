import Design
import SwiftUI

struct InferenceScreen: View {
    private let entries: [InferenceEntry] = []

    var body: some View {
        AccordionList(
            items: entries,
            title: { $0.title },
            subtitle: { $0.subtitle }
        ) { entry in
            AccordionDetailRow(entry.label, value: entry.value)
        }
    }
}

private struct InferenceEntry: Identifiable {
    let id: String
    let title: String
    let subtitle: String
    let label: String
    let value: String
}

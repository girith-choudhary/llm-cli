import SwiftUI
import Design

struct RootView: View {
    @State private var selectedSection: AppSection = .models

    var body: some View {
        ZStack(alignment: .bottom) {
            Theme.Surfaces.screen
                .ignoresSafeArea()

            sectionTitle
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            GeometryReader { proxy in
                ChildPanel(height: proxy.size.height * 0.85) {
                    sectionContent
                }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .navigationTitle("")
        .toolbar {
            ToolbarItem(placement: .principal) {
                TabSwitcher(selection: $selectedSection)
            }
        }
        .modifier(RemovesWindowTitle())
        .modifier(HiddenWindowToolbarBackground())
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .models:
            ModelsScreen()
        case .inference:
            InferenceScreen()
        case .agents:
            AgentsScreen()
        }
    }

    private var sectionTitle: some View {
        Text(selectedSection.title)
            .font(.system(size: 24, weight: .semibold, design: .default))
            .foregroundStyle(Theme.textPrimary)
            .lineLimit(1)
            .padding(.horizontal, 20)
            .padding(.top, 4)
    }
}

private struct RemovesWindowTitle: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 15.0, *) {
            content.toolbar(removing: .title)
        } else {
            content
        }
    }
}

private struct HiddenWindowToolbarBackground: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 15.0, *) {
            content.toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        } else {
            content.toolbarBackground(.hidden, for: .windowToolbar)
        }
    }
}

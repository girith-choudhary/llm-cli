import Design
import SwiftUI

struct TabSwitcher: View {
    @Binding var selection: AppSection

    private let tabs = AppSection.allCases

    var body: some View {
        HStack(spacing: 2) {
            ForEach(tabs) { tab in
                Button {
                    selection = tab
                } label: {
                    Text(tab.title)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(tab == selection ? Theme.textPrimary : Theme.textSecondary)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background {
                            if tab == selection {
                                Capsule(style: .continuous)
                                    .fill(Theme.Surfaces.tabSelected)
                            }
                        }
                        .contentShape(Capsule(style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(Theme.Surfaces.tabTrack, in: Capsule(style: .continuous))
        .fixedSize()
    }
}

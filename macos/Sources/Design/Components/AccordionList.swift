import Foundation
import SwiftUI

public enum AccordionIcon {
    case system(String)
    case asset(name: String, bundle: Bundle)
}

public enum AccordionAccessory {
    case chevron
    case button(title: String, action: () -> Void)
}

/// Shared single-open accordion used by every app screen.
public struct AccordionList<Item: Identifiable, Content: View>: View {
    private let items: [Item]
    private let title: (Item) -> String
    private let subtitle: (Item) -> String?
    private let icon: (Item) -> AccordionIcon?
    private let trailing: (Item) -> AccordionAccessory
    private let expandable: (Item) -> Bool
    private let content: (Item) -> Content

    @State private var expandedID: Item.ID?

    public init(
        items: [Item],
        title: @escaping (Item) -> String,
        subtitle: @escaping (Item) -> String? = { _ in nil },
        icon: @escaping (Item) -> AccordionIcon? = { _ in nil },
        trailing: @escaping (Item) -> AccordionAccessory = { _ in .chevron },
        expandable: @escaping (Item) -> Bool = { _ in true },
        @ViewBuilder content: @escaping (Item) -> Content
    ) {
        self.items = items
        self.title = title
        self.subtitle = subtitle
        self.icon = icon
        self.trailing = trailing
        self.expandable = expandable
        self.content = content
    }

    public var body: some View {
        ScrollView {
            VStack(spacing: 0) {
                ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                    let canExpand = expandable(item)
                    AccordionRow(
                        title: title(item),
                        subtitle: subtitle(item),
                        icon: icon(item),
                        trailing: trailing(item),
                        isExpandable: canExpand,
                        isExpanded: canExpand && expandedID == item.id,
                        content: { content(item) },
                        onToggle: { toggle(item.id) }
                    )

                    if index < items.count - 1 {
                        Rectangle()
                            .fill(Theme.Surfaces.rowBorder)
                            .frame(height: 1)
                    }
                }
            }
            .padding(.bottom, Spacing.md)
        }
        .scrollIndicators(.hidden)
    }

    private func toggle(_ id: Item.ID) {
        withAnimation(.easeInOut(duration: 0.18)) {
            expandedID = expandedID == id ? nil : id
        }
    }
}

/// Transparent outlined text button for accordion row actions.
public struct AccordionOutlineButton: View {
    private let title: String
    private let action: () -> Void

    public init(_ title: String, action: @escaping () -> Void) {
        self.title = title
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Theme.textPrimary)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .overlay {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Theme.Surfaces.controlOutline, lineWidth: 1)
                }
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(.plain)
        .fixedSize()
    }
}

/// Key/value line for accordion disclosure content.
public struct AccordionDetailRow: View {
    private let label: String
    private let value: String

    public init(_ label: String, value: String) {
        self.label = label
        self.value = value
    }

    public var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: Spacing.md) {
            Text(label)
                .font(.captionText)
                .foregroundStyle(Theme.textTertiary)
                .frame(width: 84, alignment: .leading)

            Text(value)
                .font(.system(size: 12))
                .foregroundStyle(Theme.textSecondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct AccordionRow<Content: View>: View {
    let title: String
    let subtitle: String?
    let icon: AccordionIcon?
    let trailing: AccordionAccessory
    let isExpandable: Bool
    let isExpanded: Bool
    let content: Content
    let onToggle: () -> Void

    init(
        title: String,
        subtitle: String?,
        icon: AccordionIcon?,
        trailing: AccordionAccessory,
        isExpandable: Bool,
        isExpanded: Bool,
        @ViewBuilder content: () -> Content,
        onToggle: @escaping () -> Void
    ) {
        self.title = title
        self.subtitle = subtitle
        self.icon = icon
        self.trailing = trailing
        self.isExpandable = isExpandable
        self.isExpanded = isExpanded
        self.content = content()
        self.onToggle = onToggle
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: Spacing.md) {
                if isExpandable {
                    Button(action: onToggle) {
                        rowLabel
                    }
                    .buttonStyle(.plain)
                    .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
                } else {
                    rowLabel
                }

                if case let .button(title, action) = trailing {
                    AccordionOutlineButton(title, action: action)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)

            if isExpandable && isExpanded {
                Rectangle()
                    .fill(Theme.Surfaces.rowBorder)
                    .frame(height: 1)

                content
                    .padding(.horizontal, 14)
                    .padding(.top, 12)
                    .padding(.bottom, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var rowLabel: some View {
        HStack(spacing: Spacing.md) {
            if let icon {
                AccordionLeadingIcon(icon: icon)
            }

            VStack(alignment: .leading, spacing: Spacing.xxs) {
                Text(title)
                    .font(.bodyEmphasis)
                    .foregroundStyle(Theme.textPrimary)

                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.textSecondary)
                }
            }

            Spacer(minLength: Spacing.sm)

            if isExpandable, case .chevron = trailing {
                Image(systemName: "chevron.right")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Theme.textTertiary)
                    .rotationEffect(.degrees(isExpanded ? 90 : 0))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
    }
}

private struct AccordionLeadingIcon: View {
    let icon: AccordionIcon

    var body: some View {
        Group {
            switch icon {
            case let .system(name):
                Image(systemName: name)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Theme.Palette.ink)
            case let .asset(name, bundle):
                Image(name, bundle: bundle)
                    .resizable()
                    .interpolation(.high)
                    .scaledToFit()
                    .padding(5)
            }
        }
            .frame(width: 32, height: 32)
            .background(
                Theme.Surfaces.iconTile,
                in: RoundedRectangle(cornerRadius: 9, style: .continuous)
            )
            .overlay {
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(Theme.Surfaces.iconTileBorder, lineWidth: 0.5)
            }
            .accessibilityHidden(true)
    }
}

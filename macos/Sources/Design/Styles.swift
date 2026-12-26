import AppKit
import SwiftUI

public extension Theme {
    /// App-wide surface colors, defined once for light and dark appearance.
    enum Surfaces {
        private static let background = Color.adaptive(light: 0xFFFFFF, dark: 0x1E1E1E)

        /// Main screen background.
        public static let screen = background

        /// Child component surface, slightly elevated above the parent in dark mode.
        public static let child = Color.adaptive(light: 0xFFFFFF, dark: 0x2C2C2C)

        /// Tab switcher track.
        public static let tabTrack = Color.adaptive(light: 0xEDEDED, dark: 0x2C2C2C)

        /// Active tab pill.
        public static let tabSelected = Color.adaptive(light: 0xFFFFFF, dark: 0x3E3E3E)

        /// Accordion row border and divider.
        public static let rowBorder = Color.adaptive(light: 0xE3E3E3, dark: 0x454545)

        /// Leading icon tile background.
        public static let iconTile = Color.white

        /// Leading icon tile border.
        public static let iconTileBorder = Color.black.opacity(0.08)

        /// Outline for transparent controls.
        public static let controlOutline = Color.adaptive(light: 0xC4C4C4, dark: 0x606060)
    }
}

private extension Color {
    static func adaptive(light: UInt32, dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            return NSColor(hex: isDark ? dark : light)
        })
    }
}

private extension NSColor {
    convenience init(hex: UInt32) {
        self.init(
            srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
            green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255,
            alpha: 1
        )
    }
}

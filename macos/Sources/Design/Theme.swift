import SwiftUI

public enum Theme {}

public extension Theme {
    static let surface = Color(nsColor: .controlBackgroundColor)
    static let textPrimary = Color(nsColor: .labelColor)
    static let textSecondary = Color(nsColor: .secondaryLabelColor)
    static let textTertiary = Color(nsColor: .tertiaryLabelColor)
    static let separator = Color(nsColor: .separatorColor)
    static let positive = Color(nsColor: .systemGreen)
    static let warning = Color(nsColor: .systemOrange)
    static let negative = Color(nsColor: .systemRed)

    enum Palette {
        public static let ink = Color(red: 9 / 255, green: 35 / 255, blue: 40 / 255)
        public static let deepTeal = Color(red: 18 / 255, green: 84 / 255, blue: 79 / 255)
        public static let emerald = Color(red: 42 / 255, green: 131 / 255, blue: 95 / 255)
        public static let sage = Color(red: 139 / 255, green: 187 / 255, blue: 146 / 255)
    }

    enum Radius {
        public static let small: CGFloat = 6
        public static let medium: CGFloat = 10
        public static let large: CGFloat = 16
    }
}

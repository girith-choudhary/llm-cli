import SwiftUI

@main
struct LLMApp: App {
    var body: some Scene {
        WindowGroup("LLM") {
            RootView()
                .frame(minWidth: 346, minHeight: 223)
        }
        .defaultSize(width: 576, height: 632)
    }
}

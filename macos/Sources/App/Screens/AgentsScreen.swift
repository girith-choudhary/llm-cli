import Design
import SwiftUI

struct AgentsScreen: View {
    @State private var selectedAgent: AgentSummary?

    private let agents = [
        AgentSummary(
            id: "codex",
            name: "Codex",
            provider: "OpenAI",
            command: "codex",
            logo: "codex"
        ),
        AgentSummary(
            id: "claude",
            name: "Claude",
            provider: "Anthropic",
            command: "claude",
            logo: "claude-code"
        ),
        AgentSummary(
            id: "opencode",
            name: "OpenCode",
            provider: "OpenCode",
            command: "opencode",
            logo: "opencode"
        ),
        AgentSummary(
            id: "deepseek-harness",
            name: "DeepSeek Harness",
            provider: "DeepSeek",
            command: "deepseek",
            logo: "deepseek-harness"
        ),
    ]

    @ViewBuilder
    var body: some View {
        if let agent = selectedAgent {
            AgentDetailView(title: agent.name) {
                selectedAgent = nil
            }
        } else {
            AccordionList(
                items: agents,
                title: { $0.name },
                subtitle: { $0.provider },
                icon: { .asset(name: $0.logo, bundle: .module) },
                trailing: { agent in
                    .button(title: "Configure") {
                        selectedAgent = agent
                    }
                },
                expandable: { _ in false }
            ) { _ in
                EmptyView()
            }
        }
    }
}

private struct AgentSummary: Identifiable {
    let id: String
    let name: String
    let provider: String
    let command: String
    let logo: String
}

# LLM for macOS

Native SwiftUI shell for the local LLM runtime — a thin client over the Go
backend (`llm-cli serve`), in the spirit of LM Studio.

## Build

```sh
make app     # builds build/LLM.app
make run     # builds and opens the app
make test    # runs Core tests
```

## Layout

```
macos/
├── Package.swift               # SwiftPM manifest (Swift 6, macOS 14+)
├── Scripts/build-app.sh        # assembles build/LLM.app from the SwiftPM binary
├── Resources/Info.plist        # bundle metadata
├── Sources/
│   ├── Core/                   # domain, config, ports — no SwiftUI
│   │   ├── Domain/             # ModelDescriptor, ChatMessage, ServerStatus
│   │   ├── Configuration/      # BackendConfiguration (llm-cli serve endpoint)
│   │   └── Ports/              # protocols implemented by the HTTP backend client
│   ├── Design/                 # design system: Theme, Spacing, Typography, Components
│   ├── Screens/                # one folder per screen: <Name>View + <Name>Model
│   │   ├── Chat/
│   │   ├── Models/
│   │   └── Server/
│   └── App/                    # composition root: entry point, state, navigation
│       ├── LLMApp.swift
│       ├── AppState.swift
│       ├── Navigation/         # AppSection
│       ├── Views/              # RootView, SidebarView, SettingsView
│       └── Commands/           # menu bar commands
└── Tests/CoreTests/
```

## Architecture rules

- Dependency direction is one-way: `App → Screens → Design`, and
  everything may import `Core`. `Core` imports no UI frameworks.
- Screens never import each other. Cross-screen navigation lives in
  `App` (`AppSection` + `AppState`).
- State is Observation-based: one `@Observable @MainActor` model per feature,
  owned by `AppState` and passed into views explicitly.
- The app never spawns engines or reads model files directly. The Go backend
  (`llm-cli serve`) is the source of truth; `Core/Ports` are the seam, and
  an HTTP client will implement them.
- When a feature outgrows its folder, promote it to its own SwiftPM target —
  boundaries are already enforced by imports.

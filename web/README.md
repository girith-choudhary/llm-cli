# Web (Electron app)

Built with electron-vite, React, TypeScript and Zustand.

## Structure

```
electron.vite.config.ts     main / preload / renderer build config
src/
├─ main/                    Electron main process (Node, full OS access)
│  ├─ index.js              app lifecycle and wiring
│  ├─ window.js             window creation, translucency, navigation guards
│  ├─ ipc.js                validated IPC handlers
│  └─ store.js              durable settings store (JSON in userData)
├─ preload/                 contextBridge API exposed as window.api
├─ shared/                  constants shared between main and preload
└─ renderer/                UI (Chromium, sandboxed)
   ├─ index.html            Vite entry
   └─ src/
      ├─ main.tsx           React bootstrap
      ├─ App.tsx            overall layout (left | main | right)
      ├─ styles.css         global theme and layout variables
      ├─ env.d.ts           window.api typings
      ├─ stores/
      │  └─ layoutStore.ts  Zustand store for sidebar state
      └─ components/
         ├─ LeftSidebar/    index.tsx + styles.css
         ├─ RightSidebar/   index.tsx + styles.css
         └─ MainSection/    index.tsx + styles.css
```

## Security model

- `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, `webviewTag: false`.
- The preload exposes a small named API (`window.api`) instead of `ipcRenderer`.
- The main process validates every IPC sender and every payload.
- Navigation and window opening are denied; permission requests are denied by default.
- The renderer has a Content-Security-Policy.

## State management

- **Renderer UI state** – Zustand (`stores/layoutStore.ts`) for things like sidebar
  visibility. Components subscribe to the slices they need.
- **Durable state** – settings in the main process (`src/main/store.js`), persisted to
  `userData/settings.json`, exposed to the renderer through `window.api`.
- **Server state** – shared data lives in the FastAPI server; the renderer treats the
  API as the source of truth.

## Run

```sh
npm install
npm run dev      # electron-vite dev server with HMR
npm run build    # production build into out/
npm start        # preview the production build
```

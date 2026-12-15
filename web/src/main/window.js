const { BrowserWindow, session } = require("electron");
const path = require("node:path");

const isMac = process.platform === "darwin";
const isWindows = process.platform === "win32";

// Translucent, chrome-less window: vibrancy on macOS, acrylic on Windows 11.
const appearance = isMac
  ? {
      titleBarStyle: "hiddenInset",
      trafficLightPosition: { x: 18, y: 18 },
      vibrancy: "under-window",
      visualEffectState: "active",
      backgroundColor: "#00000000",
    }
  : isWindows
    ? {
        titleBarStyle: "hidden",
        titleBarOverlay: { color: "#00000000", symbolColor: "#8e8e93", height: 48 },
        backgroundMaterial: "acrylic",
        backgroundColor: "#00000000",
      }
    : {};

function createMainWindow() {
  const win = new BrowserWindow({
    width: 1200,
    height: 800,
    minWidth: 820,
    minHeight: 560,
    show: false,
    autoHideMenuBar: true,
    ...appearance,
    webPreferences: {
      preload: path.join(__dirname, "..", "preload", "index.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webviewTag: false,
    },
  });

  win.once("ready-to-show", () => win.show());

  if (!isMac) {
    win.setMenuBarVisibility(false);
  }

  // The app never needs to open external pages inside a window.
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (event) => event.preventDefault());

  win.webContents.on("render-process-gone", (_event, details) => {
    console.error("Renderer process gone:", details.reason);
  });

  // electron-vite serves the renderer from a dev server while developing.
  if (process.env.ELECTRON_RENDERER_URL) {
    win.loadURL(process.env.ELECTRON_RENDERER_URL);
  } else {
    win.loadFile(path.join(__dirname, "..", "renderer", "index.html"));
  }
  return win;
}

// Deny every permission request (camera, notifications, geolocation, ...)
// until a feature actually needs one.
function lockDownSession() {
  session.defaultSession.setPermissionRequestHandler(
    (_webContents, _permission, callback) => callback(false),
  );
}

module.exports = { createMainWindow, lockDownSession };

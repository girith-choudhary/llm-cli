const { app, BrowserWindow, ipcMain } = require("electron");
const { IPC } = require("../shared/ipc-channels");

// Allowlist of settings the renderer may read or write, with sanitizers.
const SETTING_VALIDATORS = {
  apiBaseUrl(value) {
    if (typeof value !== "string" || value.length > 2048) return null;
    try {
      const url = new URL(value);
      if (url.protocol !== "http:" && url.protocol !== "https:") return null;
      return url.toString().replace(/\/$/, "");
    } catch {
      return null;
    }
  },
  theme(value) {
    return ["light", "dark", "system"].includes(value) ? value : null;
  },
};

// Only frames loaded from our own local files may talk to the main process.
function assertTrustedSender(event) {
  const url = event.senderFrame?.url ?? "";
  const devUrl = process.env.ELECTRON_RENDERER_URL;
  const trusted = url.startsWith("file://") || (devUrl && url.startsWith(devUrl));
  if (!trusted) {
    throw new Error(`Unauthorized IPC sender: ${url}`);
  }
}

function broadcast(channel, payload) {
  for (const win of BrowserWindow.getAllWindows()) {
    win.webContents.send(channel, payload);
  }
}

function registerIpcHandlers(settings) {
  ipcMain.handle(IPC.SETTINGS_GET, (event, key) => {
    assertTrustedSender(event);
    if (!Object.hasOwn(SETTING_VALIDATORS, key)) {
      throw new Error(`Unknown setting: ${key}`);
    }
    return settings.get(key);
  });

  ipcMain.handle(IPC.SETTINGS_SET, (event, key, value) => {
    assertTrustedSender(event);
    if (!Object.hasOwn(SETTING_VALIDATORS, key)) {
      throw new Error(`Unknown setting: ${key}`);
    }
    const clean = SETTING_VALIDATORS[key](value);
    if (clean === null) {
      throw new Error(`Invalid value for setting: ${key}`);
    }
    const next = settings.set(key, clean);
    broadcast(IPC.SETTINGS_CHANGED, next);
    return next;
  });

  ipcMain.handle(IPC.APP_INFO, (event) => {
    assertTrustedSender(event);
    return {
      name: app.getName(),
      version: app.getVersion(),
      platform: process.platform,
    };
  });
}

module.exports = { registerIpcHandlers };

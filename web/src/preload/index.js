const { contextBridge, ipcRenderer } = require("electron");

// Keep in sync with src/shared/ipc-channels.js. A sandboxed preload can only
// require the electron module, so the shared constants cannot be imported
// here without a bundler.
const CHANNELS = {
  settingsGet: "settings:get",
  settingsSet: "settings:set",
  settingsChanged: "settings:changed",
  appInfo: "app:info",
};

// Expose a small, named API only. Never expose ipcRenderer itself, and never
// forward the raw IPC event object to the renderer.
contextBridge.exposeInMainWorld("api", {
  getSetting: (key) => ipcRenderer.invoke(CHANNELS.settingsGet, key),
  setSetting: (key, value) => ipcRenderer.invoke(CHANNELS.settingsSet, key, value),
  getAppInfo: () => ipcRenderer.invoke(CHANNELS.appInfo),
  onSettingsChanged: (callback) => {
    const listener = (_event, settings) => callback(settings);
    ipcRenderer.on(CHANNELS.settingsChanged, listener);
    return () => ipcRenderer.removeListener(CHANNELS.settingsChanged, listener);
  },
});

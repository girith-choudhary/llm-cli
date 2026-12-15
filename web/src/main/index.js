import { app, BrowserWindow } from "electron";
import { createMainWindow, lockDownSession } from "./window";
import { registerIpcHandlers } from "./ipc";
import { SettingsStore } from "./store";

// Force the sandbox for every renderer, regardless of per-window options.
app.enableSandbox();

app.whenReady().then(() => {
  lockDownSession();

  const settings = new SettingsStore();
  registerIpcHandlers(settings);
  createMainWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

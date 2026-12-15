const { app, BrowserWindow } = require("electron");
const { createMainWindow, lockDownSession } = require("./window");
const { registerIpcHandlers } = require("./ipc");
const { SettingsStore } = require("./store");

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

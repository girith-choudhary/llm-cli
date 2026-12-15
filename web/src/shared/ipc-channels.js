// Channel names shared by the main process and the preload bridge.
// A sandboxed preload can only require the electron module, so the preload
// keeps its own copy of these strings (see src/preload/index.js).
const IPC = Object.freeze({
  SETTINGS_GET: "settings:get",
  SETTINGS_SET: "settings:set",
  SETTINGS_CHANGED: "settings:changed",
  APP_INFO: "app:info",
});

module.exports = { IPC };

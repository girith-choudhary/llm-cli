const { app } = require("electron");
const fs = require("node:fs");
const path = require("node:path");

const DEFAULTS = Object.freeze({
  apiBaseUrl: "http://127.0.0.1:8000",
  theme: "system",
});

// Durable state lives in the main process and is persisted to userData.
// Renderers only ever hold a synchronized copy of it.
class SettingsStore {
  constructor(filename = "settings.json") {
    this.file = path.join(app.getPath("userData"), filename);
    this.data = { ...DEFAULTS, ...this.#read() };
  }

  #read() {
    try {
      const raw = JSON.parse(fs.readFileSync(this.file, "utf8"));
      return raw && typeof raw === "object" ? raw : {};
    } catch {
      return {};
    }
  }

  #write() {
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    const tmp = `${this.file}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(this.data, null, 2));
    fs.renameSync(tmp, this.file);
  }

  get(key) {
    return this.data[key];
  }

  all() {
    return { ...this.data };
  }

  set(key, value) {
    this.data[key] = value;
    this.#write();
    return this.all();
  }
}

module.exports = { SettingsStore, DEFAULTS };

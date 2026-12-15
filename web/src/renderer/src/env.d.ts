/// <reference types="vite/client" />

interface AppInfo {
  name: string;
  version: string;
  platform: string;
}

interface Window {
  api?: {
    getSetting: (key: string) => Promise<string>;
    setSetting: (key: string, value: string) => Promise<Record<string, string>>;
    getAppInfo: () => Promise<AppInfo>;
    onSettingsChanged: (callback: (settings: Record<string, string>) => void) => () => void;
  };
}

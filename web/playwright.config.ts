import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8766",
    channel: process.env.CHROME_CHANNEL || "chrome",
    viewport: { width: 1440, height: 900 },
    reducedMotion: "reduce",
  },
  webServer: {
    command: "cd .. && .venv/bin/python -m agent.web --port 8766",
    url: "http://127.0.0.1:8766/api/info",
    timeout: 15000,
  },
});

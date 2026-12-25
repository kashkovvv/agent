import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./notes-tests",
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8767",
    channel: process.env.CHROME_CHANNEL || "chrome",
    reducedMotion: "reduce",
  },
  webServer: {
    command: "cd .. && .venv/bin/python -m tests.test_notes_interfaces",
    url: "http://127.0.0.1:8767/api/info",
  },
});

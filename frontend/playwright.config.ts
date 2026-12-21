import { defineConfig, devices } from "@playwright/test";

// The live spec needs the real API. It gets its own API and UI servers on ports that
// `make dev` and `make pilot` do not use, and never reuses a running server: a reused
// pilot server would receive the test's rankings and survey in its evaluation log.
// Session and evaluation data go to a temporary directory.
const apiData = "/tmp/cc-e2e-data";
const API_PORT = 8001;
const UI_PORT = 5174;

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${UI_PORT}`,
    trace: "on-first-retry",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `uv run --locked fastapi dev src/closet_canvas/web.py --host 127.0.0.1 --port ${API_PORT}`,
      cwd: "..",
      url: `http://127.0.0.1:${API_PORT}/health`,
      timeout: 120_000,
      reuseExistingServer: false,
      env: {
        CC_SESSION_DIR: `${apiData}/sessions`,
        CC_EVALUATION_DIR: `${apiData}/evaluation`,
        // CI sets this to the tiny fixture catalog; locally the 1k catalog is used.
        ...(process.env.CC_CATALOG_DIR ? { CC_CATALOG_DIR: process.env.CC_CATALOG_DIR } : {}),
      },
    },
    {
      // --bypass-lock: Vite allows one dev server per project, and `make dev` may hold it.
      command: `npm run dev -- --host 127.0.0.1 --port ${UI_PORT} --strictPort --bypass-lock`,
      url: `http://127.0.0.1:${UI_PORT}`,
      timeout: 120_000,
      reuseExistingServer: false,
      env: { CC_API_URL: `http://127.0.0.1:${API_PORT}` },
    },
  ],
});

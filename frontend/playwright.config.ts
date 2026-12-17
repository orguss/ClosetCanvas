import { defineConfig, devices } from "@playwright/test";

// The live spec needs the real API. Session and evaluation data go to a temp
// directory so a test run never touches the local pilot data.
const apiData = "/tmp/cc-e2e-data";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "on-first-retry",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: "uv run --locked fastapi dev app/recommender_main.py --host 127.0.0.1 --port 8000",
      cwd: "..",
      url: "http://127.0.0.1:8000/health",
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
      env: {
        CC_SESSION_DIR: `${apiData}/sessions`,
        CC_EVALUATION_DIR: `${apiData}/evaluation`,
        // CI sets this to the tiny fixture catalog; locally the 1k catalog is used.
        ...(process.env.CC_CATALOG_DIR ? { CC_CATALOG_DIR: process.env.CC_CATALOG_DIR } : {}),
      },
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --strictPort",
      url: "http://127.0.0.1:5173",
      timeout: 120_000,
      reuseExistingServer: !process.env.CI,
    },
  ],
});

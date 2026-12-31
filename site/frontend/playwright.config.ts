import { defineConfig, devices } from "@playwright/test";

// The live spec needs the real API. It gets its own API and UI servers on ports that
// `make dev` and `make pilot` do not use, and never reuses a running server: a reused
// pilot server would store the test's rankings and survey with the testers' own.
const databaseUrl = process.env.CC_E2E_DATABASE_URL;
if (!databaseUrl) {
  throw new Error("Set CC_E2E_DATABASE_URL to a database with the catalog loaded. The tests add sessions to it.");
}
const API_PORT = 8001;
const UI_PORT = 5174;

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${UI_PORT}`,
    trace: "on-first-retry",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `uv run --locked fastapi dev site/src/closet_site/web.py --host 127.0.0.1 --port ${API_PORT}`,
      cwd: "../..",
      url: `http://127.0.0.1:${API_PORT}/health`,
      timeout: 120_000,
      reuseExistingServer: false,
      env: {
        CC_DATABASE_URL: databaseUrl,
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

import { defineConfig, devices } from "@playwright/test";

const isCI = Boolean(process.env.CI);
const baseURL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:3000";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: isCI,
  retries: isCI ? 1 : 0,
  workers: isCI ? 2 : 2,
  reporter: isCI ? [["github"], ["list"]] : [["list"]],
  timeout: 30_000,
  expect: {
    timeout: 8_000,
  },
  use: {
    baseURL,
    trace: "on-first-retry",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "desktop-chrome",
      use: {
        ...devices["Desktop Chrome"],
        ...(isCI ? {} : { channel: "chrome" }),
        viewport: { width: 1440, height: 960 },
      },
    },
  ],
  ...(isCI
    ? {
        webServer: [
          {
            command: "node e2e/mock-api-server.mjs",
            url: "http://127.0.0.1:8000/api/v1/system/health",
            reuseExistingServer: true,
            timeout: 20_000,
          },
          {
            command: "pnpm start -H 127.0.0.1 -p 3000",
            url: "http://127.0.0.1:3000",
            reuseExistingServer: true,
            timeout: 60_000,
            env: {
              ...process.env,
              ENABLE_WEB_MANUAL_INGEST: "true",
              INGEST_SECRET: "playwright-e2e-mock-secret-9f8e7d6c",
            },
          },
        ],
      }
    : {}),
});

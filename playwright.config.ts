import { defineConfig, devices } from "@playwright/test";

/**
 * Playwright configuration for Research Agent web testing.
 *
 * Test files are organized by section matching the QA Test Plan:
 * - 01-navigation.spec.ts: Section 1 - Navigation & Layout
 * - 02-search.spec.ts: Section 2 - Search Page
 * - 03-rank-cluster.spec.ts: Section 3 - Rank & Cluster Page
 * - 04-clarify.spec.ts: Section 4 - Clarify Page
 * - 05-report.spec.ts: Section 5 - Report Page
 * - 06-e2e-workflow.spec.ts: Section 6 - End-to-End Workflows
 * - 07-error-handling.spec.ts: Section 7 - Error Handling
 *
 * @see https://playwright.dev/docs/test-configuration
 */
export default defineConfig({
  testDir: "./tests/e2e",

  // Run tests in files sequentially (state-dependent tests)
  fullyParallel: false,

  // Fail the build on CI if test.only left in code
  forbidOnly: !!process.env.CI,

  // Retry on CI only
  retries: process.env.CI ? 2 : 0,

  // Single worker for state-dependent tests
  workers: 1,

  // Reporter configuration
  reporter: [
    ["html", { open: "never" }],
    ["list"],
  ],

  // Shared settings for all projects
  use: {
    baseURL: "http://localhost:8000",

    // Collect trace on first retry
    trace: "on-first-retry",

    // Screenshot on failure
    screenshot: "only-on-failure",

    // Video on failure (helpful for debugging)
    video: "on-first-retry",

    // Timeouts
    actionTimeout: 10000,
    navigationTimeout: 30000,
  },

  // Global timeout per test
  timeout: 120000,

  // Expect timeout
  expect: {
    timeout: 10000,
  },

  // Projects for different browsers
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
    // Uncomment to test on more browsers
    // {
    //   name: "firefox",
    //   use: { ...devices["Desktop Firefox"] },
    // },
    // {
    //   name: "webkit",
    //   use: { ...devices["Desktop Safari"] },
    // },
  ],

  // Web server configuration
  webServer: {
    command: "uv run uvicorn research_agent.main:app --host 0.0.0.0 --port 8000",
    url: "http://localhost:8000",
    reuseExistingServer: !process.env.CI,
    timeout: 120 * 1000,
    stdout: "pipe",
    stderr: "pipe",
  },
});

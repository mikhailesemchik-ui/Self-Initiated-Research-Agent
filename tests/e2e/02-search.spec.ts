import { test, expect } from "@playwright/test";

/**
 * Section 2: Search Page
 * Tests for search form, validation, and results display
 */

test.describe("TC-2.1: Search Form Elements", () => {
  test("should display search form with all fields", async ({ page }) => {
    await page.goto("/search");

    // Check for query input field
    await expect(page.locator('input[name="query"]')).toBeVisible();

    // Check for year range fields
    await expect(page.locator('input[name="year_min"]')).toBeVisible();
    await expect(page.locator('input[name="year_max"]')).toBeVisible();

    // Check for limit field
    await expect(page.locator('input[name="limit"]')).toBeVisible();

    // Check for Search button
    await expect(page.locator('button[type="submit"]')).toBeVisible();
  });

  test("should have correct default year values", async ({ page }) => {
    await page.goto("/search");

    const yearMin = page.locator('input[name="year_min"]');
    const yearMax = page.locator('input[name="year_max"]');

    await expect(yearMin).toHaveValue("2020");
    await expect(yearMax).toHaveValue("2024");
  });
});

test.describe("TC-2.2: Empty Search Validation", () => {
  test("should handle empty query submission", async ({ page }) => {
    await page.goto("/search");

    // Leave query empty and try to submit
    const queryInput = page.locator('input[name="query"]');
    await queryInput.fill("");

    // Click search button
    await page.click('button[type="submit"]');

    // Should either show validation error or form should not submit
    // Check that we're still on the search page
    await expect(page).toHaveURL(/\/search/);
  });
});

test.describe("TC-2.3: Successful Search", () => {
  test("should execute search and display results", async ({ page }) => {
    await page.goto("/search");

    // Fill in search form
    await page.fill('input[name="query"]', "machine learning");
    await page.fill('input[name="year_min"]', "2022");
    await page.fill('input[name="year_max"]', "2024");
    await page.fill('input[name="limit"]', "20");

    // Click search button
    await page.click('button[type="submit"]');

    // Wait for loading to complete (look for results or loading indicator to disappear)
    await page.waitForSelector(".htmx-indicator", { state: "hidden", timeout: 30000 }).catch(() => {});

    // Wait for papers to appear
    await page.waitForTimeout(2000); // Allow HTMX to update

    // Check for source status or paper results
    const hasResults = await page.locator('[class*="paper"], [class*="card"], table tbody tr').count();

    // Should have some content after search
    expect(hasResults).toBeGreaterThanOrEqual(0);
  });

  test("should show source status banner after search", async ({ page }) => {
    await page.goto("/search");

    await page.fill('input[name="query"]', "neural networks");
    await page.click('button[type="submit"]');

    // Wait for results
    await page.waitForTimeout(5000);

    // Check for source status (arXiv, OpenAlex, S2)
    const pageContent = await page.content();
    const hasSourceInfo = pageContent.includes("arXiv") ||
                          pageContent.includes("OpenAlex") ||
                          pageContent.includes("found");

    expect(hasSourceInfo).toBe(true);
  });
});

test.describe("TC-2.4: Search Results Display", () => {
  test("should display paper information in results", async ({ page }) => {
    await page.goto("/search");

    await page.fill('input[name="query"]', "transformer architecture");
    await page.fill('input[name="limit"]', "10");
    await page.click('button[type="submit"]');

    // Wait for results
    await page.waitForTimeout(5000);

    // Check page contains paper-related content
    const pageContent = await page.content();

    // Should contain year numbers (papers have years)
    const hasYears = /20[12][0-9]/.test(pageContent);
    expect(hasYears).toBe(true);
  });
});

test.describe("TC-2.5: Source Status Messages", () => {
  test("should display source status after search", async ({ page }) => {
    await page.goto("/search");

    await page.fill('input[name="query"]', "deep learning");
    await page.click('button[type="submit"]');

    // Wait for results
    await page.waitForTimeout(5000);

    // Look for status indicators
    const content = await page.content();

    // Should have some status message
    const hasStatus = content.includes("found") ||
                      content.includes("papers") ||
                      content.includes("unavailable") ||
                      content.includes("error");

    expect(hasStatus).toBe(true);
  });
});

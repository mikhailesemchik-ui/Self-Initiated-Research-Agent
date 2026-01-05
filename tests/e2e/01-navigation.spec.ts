import { test, expect } from "@playwright/test";

/**
 * Section 1: Navigation & Layout
 * Tests for routing, navigation links, page titles, and responsive design
 */

test.describe("TC-1.1: Root Redirect", () => {
  test("should redirect from root to /search", async ({ page }) => {
    // Step 1: Navigate to root
    await page.goto("/");

    // Step 2: Check URL redirected to /search
    await expect(page).toHaveURL(/\/search/);
  });
});

test.describe("TC-1.2: Navigation Links", () => {
  test("should display all navigation links", async ({ page }) => {
    await page.goto("/search");

    // Step 1: Check all nav links are visible
    await expect(page.locator('a[href="/search"]')).toBeVisible();
    await expect(page.locator('a[href="/rank-cluster"]')).toBeVisible();
    await expect(page.locator('a[href="/clarify"]')).toBeVisible();
    await expect(page.locator('a[href="/report"]')).toBeVisible();
  });

  test("should navigate to Rank & Cluster page", async ({ page }) => {
    await page.goto("/search");
    await page.click('a[href="/rank-cluster"]');
    await expect(page).toHaveURL(/\/rank-cluster/);
  });

  test("should navigate to Clarify page", async ({ page }) => {
    await page.goto("/search");
    await page.click('a[href="/clarify"]');
    await expect(page).toHaveURL(/\/clarify/);
  });

  test("should navigate to Report page", async ({ page }) => {
    await page.goto("/search");
    await page.click('a[href="/report"]');
    await expect(page).toHaveURL(/\/report/);
  });

  test("should navigate back to Search page", async ({ page }) => {
    await page.goto("/rank-cluster");
    await page.click('a[href="/search"]');
    await expect(page).toHaveURL(/\/search/);
  });
});

test.describe("TC-1.3: Page Titles", () => {
  test("Search page has correct title", async ({ page }) => {
    await page.goto("/search");
    await expect(page).toHaveTitle(/Research Agent/);
  });

  test("Rank & Cluster page has correct title", async ({ page }) => {
    await page.goto("/rank-cluster");
    await expect(page).toHaveTitle(/Rank.*Cluster|Research Agent/);
  });

  test("Clarify page has correct title", async ({ page }) => {
    await page.goto("/clarify");
    await expect(page).toHaveTitle(/Clarify|Research Agent/);
  });

  test("Report page has correct title", async ({ page }) => {
    await page.goto("/report");
    await expect(page).toHaveTitle(/Report|Research Agent/);
  });
});

test.describe("TC-1.4: Responsive Layout", () => {
  test("should display correctly on mobile", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await page.goto("/search");

    // Page should load without horizontal scroll
    const body = page.locator("body");
    await expect(body).toBeVisible();

    // Check no horizontal overflow
    const scrollWidth = await page.evaluate(() => document.body.scrollWidth);
    const clientWidth = await page.evaluate(() => document.body.clientWidth);
    expect(scrollWidth).toBeLessThanOrEqual(clientWidth + 10); // 10px tolerance
  });

  test("should display correctly on tablet", async ({ page }) => {
    await page.setViewportSize({ width: 768, height: 1024 });
    await page.goto("/search");
    await expect(page.locator("body")).toBeVisible();
  });

  test("should display correctly on desktop", async ({ page }) => {
    await page.setViewportSize({ width: 1200, height: 800 });
    await page.goto("/search");
    await expect(page.locator("body")).toBeVisible();
  });
});

import { test, expect } from "@playwright/test";

/**
 * Section 3: Rank & Cluster Page
 * Tests for weight sliders, validation, presets, ranking, and clustering
 */

test.describe("TC-3.1: Page Without Papers", () => {
  test("should show warning when no papers loaded", async ({ page }) => {
    // Use a fresh session by clearing cookies
    await page.context().clearCookies();

    await page.goto("/rank-cluster");

    // Check for warning message about no papers
    const content = await page.content();
    const hasWarning = content.includes("No papers") ||
                       content.includes("search first") ||
                       content.includes("warning");

    expect(hasWarning).toBe(true);
  });

  test("should have disabled rank button when no papers", async ({ page }) => {
    await page.context().clearCookies();
    await page.goto("/rank-cluster");

    const rankButton = page.locator('button[type="submit"]').first();

    // Button should be disabled
    await expect(rankButton).toBeDisabled();
  });
});

test.describe("TC-3.2: Weight Sliders", () => {
  test("should display all weight sliders", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Check for weight sliders
    await expect(page.locator('input[name="weight_rel"]')).toBeVisible();
    await expect(page.locator('input[name="weight_recency"]')).toBeVisible();
    await expect(page.locator('input[name="weight_cite"]')).toBeVisible();
  });

  test("should update percentage display when slider moves", async ({ page }) => {
    await page.goto("/rank-cluster");

    const relSlider = page.locator('input[name="weight_rel"]');

    // Get initial value display
    const initialValue = await page.locator("#weight_rel_value").textContent();

    // Change slider value
    await relSlider.fill("0.8");

    // Trigger input event
    await relSlider.dispatchEvent("input");

    // Check value updated
    const newValue = await page.locator("#weight_rel_value").textContent();
    expect(newValue).toContain("80%");
  });
});

test.describe("TC-3.3: Weight Validation", () => {
  test("should show error when weights don't sum to 100%", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Set weights that sum to more than 100%
    await page.locator('input[name="weight_rel"]').fill("0.4");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");

    await page.locator('input[name="weight_recency"]').fill("0.4");
    await page.locator('input[name="weight_recency"]').dispatchEvent("input");

    await page.locator('input[name="weight_cite"]').fill("0.4");
    await page.locator('input[name="weight_cite"]').dispatchEvent("input");

    // Check for error message
    const errorDiv = page.locator("#weight-error");
    await expect(errorDiv).toBeVisible();
  });

  test("should show normalize button when weights invalid", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Set invalid weights
    await page.locator('input[name="weight_rel"]').fill("0.5");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");
    await page.locator('input[name="weight_recency"]').fill("0.5");
    await page.locator('input[name="weight_recency"]').dispatchEvent("input");
    await page.locator('input[name="weight_cite"]').fill("0.5");
    await page.locator('input[name="weight_cite"]').dispatchEvent("input");

    // Check for normalize button
    const normalizeBtn = page.locator("#normalize-btn");
    await expect(normalizeBtn).toBeVisible();
  });

  test("should normalize weights when clicking normalize button", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Set invalid weights
    await page.locator('input[name="weight_rel"]').fill("0.4");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");
    await page.locator('input[name="weight_recency"]').fill("0.4");
    await page.locator('input[name="weight_recency"]').dispatchEvent("input");
    await page.locator('input[name="weight_cite"]').fill("0.4");
    await page.locator('input[name="weight_cite"]').dispatchEvent("input");

    // Click normalize
    await page.click("#normalize-btn");

    // Check total is now 100%
    const totalText = await page.locator("#weight-total").textContent();
    expect(totalText).toBe("100%");
  });
});

test.describe("TC-3.4: Preset Buttons", () => {
  test("should have all preset buttons", async ({ page }) => {
    await page.goto("/rank-cluster");

    await expect(page.locator('[data-preset="balanced"]')).toBeVisible();
    await expect(page.locator('[data-preset="freshness"]')).toBeVisible();
    await expect(page.locator('[data-preset="academic"]')).toBeVisible();
    await expect(page.locator('[data-preset="exploratory"]')).toBeVisible();
  });

  test("should set Balanced preset correctly", async ({ page }) => {
    await page.goto("/rank-cluster");

    await page.click('[data-preset="balanced"]');

    // Check weights: 60%, 20%, 20%
    const relValue = await page.locator('input[name="weight_rel"]').inputValue();
    const recencyValue = await page.locator('input[name="weight_recency"]').inputValue();
    const citeValue = await page.locator('input[name="weight_cite"]').inputValue();

    expect(parseFloat(relValue)).toBeCloseTo(0.6, 1);
    expect(parseFloat(recencyValue)).toBeCloseTo(0.2, 1);
    expect(parseFloat(citeValue)).toBeCloseTo(0.2, 1);
  });

  test("should set Freshness preset correctly", async ({ page }) => {
    await page.goto("/rank-cluster");

    await page.click('[data-preset="freshness"]');

    // Check weights: 40%, 50%, 10%
    const relValue = await page.locator('input[name="weight_rel"]').inputValue();
    const recencyValue = await page.locator('input[name="weight_recency"]').inputValue();
    const citeValue = await page.locator('input[name="weight_cite"]').inputValue();

    expect(parseFloat(relValue)).toBeCloseTo(0.4, 1);
    expect(parseFloat(recencyValue)).toBeCloseTo(0.5, 1);
    expect(parseFloat(citeValue)).toBeCloseTo(0.1, 1);
  });

  test("should set Academic preset correctly", async ({ page }) => {
    await page.goto("/rank-cluster");

    await page.click('[data-preset="academic"]');

    // Check weights: 30%, 20%, 50%
    const relValue = await page.locator('input[name="weight_rel"]').inputValue();
    const recencyValue = await page.locator('input[name="weight_recency"]').inputValue();
    const citeValue = await page.locator('input[name="weight_cite"]').inputValue();

    expect(parseFloat(relValue)).toBeCloseTo(0.3, 1);
    expect(parseFloat(recencyValue)).toBeCloseTo(0.2, 1);
    expect(parseFloat(citeValue)).toBeCloseTo(0.5, 1);
  });

  test("should show Custom when slider manually adjusted", async ({ page }) => {
    await page.goto("/rank-cluster");

    // First set a preset
    await page.click('[data-preset="balanced"]');

    // Then manually adjust a slider
    await page.locator('input[name="weight_rel"]').fill("0.7");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");

    // Check preset label shows Custom
    const presetLabel = await page.locator("#current-preset").textContent();
    expect(presetLabel).toContain("Custom");
  });
});

test.describe("TC-3.5: Ranking Papers (requires search first)", () => {
  test.beforeEach(async ({ page }) => {
    // First do a search to get papers
    await page.goto("/search");
    await page.fill('input[name="query"]', "machine learning");
    await page.fill('input[name="limit"]', "15");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);
  });

  test("should rank papers successfully", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Set valid weights using preset
    await page.click('[data-preset="balanced"]');

    // Set top_k
    await page.fill('input[name="top_k"]', "10");

    // Click rank button
    await page.click("#rank-btn");

    // Wait for ranking to complete
    await page.waitForTimeout(5000);

    // Check for ranked papers table
    const content = await page.content();
    const hasRankedPapers = content.includes("Ranked Papers") ||
                            content.includes("Score") ||
                            content.includes("Rank");

    expect(hasRankedPapers).toBe(true);
  });
});

test.describe("TC-3.6: Clustering Section", () => {
  test("should have clustering section", async ({ page }) => {
    await page.goto("/rank-cluster");

    // Check for clustering section
    const clusteringSection = page.locator("#clustering-section");
    await expect(clusteringSection).toBeVisible();
  });

  test("should have n_clusters input", async ({ page }) => {
    await page.goto("/rank-cluster");

    const nClustersInput = page.locator('input[name="n_clusters"]');
    await expect(nClustersInput).toBeVisible();
  });
});

test.describe("TC-3.7: Re-Clustering (C-04 Fix)", () => {
  test.beforeEach(async ({ page }) => {
    // Setup: search, rank, and cluster
    await page.goto("/search");
    await page.fill('input[name="query"]', "neural networks");
    await page.fill('input[name="limit"]', "15");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);
  });

  test("should show Refresh Clusters after initial clustering", async ({ page }) => {
    // First cluster
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Check button text changed
    const buttonText = await page.locator("#cluster-btn").textContent();
    expect(buttonText?.toLowerCase()).toContain("refresh");
  });
});

test.describe("TC-3.X: No Duplicate Clustering Sections Bug Fix", () => {
  test.beforeEach(async ({ page }) => {
    // Setup: search and rank to get clusters
    await page.goto("/search");
    await page.fill('input[name="query"]', "deep learning");
    await page.fill('input[name="limit"]', "15");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);
  });

  test("should have exactly ONE clustering-section element", async ({ page }) => {
    // Cluster first
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Check there's exactly ONE element with id="clustering-section"
    const clusteringSections = page.locator("#clustering-section");
    const count = await clusteringSections.count();

    // BUG FIX VERIFICATION: There should be exactly 1 clustering section, not 2
    expect(count).toBe(1);
  });

  test("should not duplicate clustering UI after refreshing clusters", async ({ page }) => {
    // Cluster
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Refresh clusters (click again)
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Count clustering sections - should still be 1
    const clusteringSections = page.locator("#clustering-section");
    const count = await clusteringSections.count();

    expect(count).toBe(1);
  });

  test("should have exactly one Clustering heading after clustering", async ({ page }) => {
    // Cluster
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Count h3 elements with text "Clustering"
    const clusteringHeadings = page.locator('h3:has-text("Clustering")');
    const count = await clusteringHeadings.count();

    // Should be exactly 1 Clustering heading (not duplicated)
    expect(count).toBe(1);
  });
});

test.describe("TC-3.8: Dirty State Tracking (R4 Fix)", () => {
  test.beforeEach(async ({ page }) => {
    // Setup: search and rank
    await page.goto("/search");
    await page.fill('input[name="query"]', "computer vision");
    await page.fill('input[name="limit"]', "10");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);
  });

  test("should disable cluster button when weights changed", async ({ page }) => {
    // Cluster first
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Change a weight
    await page.locator('input[name="weight_rel"]').fill("0.5");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");

    // Cluster button should be disabled
    const clusterBtn = page.locator("#cluster-btn");
    await expect(clusterBtn).toBeDisabled();
  });

  test("should show warning when parameters changed after clustering", async ({ page }) => {
    // Cluster first
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Change a weight
    await page.locator('input[name="weight_rel"]').fill("0.5");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");

    // Check for dirty status warning
    const dirtyStatus = page.locator("#cluster-status-dirty");
    await expect(dirtyStatus).toBeVisible();
  });
});

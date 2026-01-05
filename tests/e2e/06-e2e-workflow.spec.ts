import { test, expect } from "@playwright/test";

/**
 * Section 6: End-to-End Workflow
 * Tests for complete user journeys through the application
 */

test.describe("TC-6.1: Complete Happy Path", () => {
  test("should complete full workflow: search -> rank -> cluster -> clarify -> report", async ({ page }) => {
    // Increase timeout for full workflow
    test.setTimeout(180000);

    // Step 1: Start fresh session
    await page.context().clearCookies();

    // Step 2: Search
    await page.goto("/search");
    await page.fill('input[name="query"]', "deep learning transformers");
    await page.fill('input[name="year_min"]', "2022");
    await page.fill('input[name="year_max"]', "2024");
    await page.fill('input[name="limit"]', "20");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(8000);

    // Verify papers found
    let content = await page.content();
    expect(content.includes("found") || content.includes("papers")).toBe(true);

    // Step 3: Go to Rank & Cluster
    await page.goto("/rank-cluster");
    content = await page.content();
    expect(content.includes("papers loaded") || content.includes("Ready")).toBe(true);

    // Step 4: Set Academic preset
    await page.click('[data-preset="academic"]');

    // Step 5: Set Top K = 15
    await page.fill('input[name="top_k"]', "15");

    // Step 6: Click Rank Papers
    await page.click("#rank-btn");
    await page.waitForTimeout(5000);

    // Verify ranking completed
    content = await page.content();
    expect(content.includes("Ranked") || content.includes("Score")).toBe(true);

    // Step 7: Set clusters = 4
    await page.fill('input[name="n_clusters"]', "4");

    // Step 8: Click Cluster Papers
    await page.click("#cluster-btn");
    await page.waitForTimeout(5000);

    // Verify clusters created
    content = await page.content();
    expect(content.includes("Cluster") || content.includes("cluster")).toBe(true);

    // Step 9: Go to Clarify
    await page.goto("/clarify");

    // Load questions
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();
    if (await loadBtn.isEnabled()) {
      await loadBtn.click();
      await page.waitForTimeout(5000);
    }

    // Step 10-11: Answer questions (if any) and apply
    const radioButtons = page.locator('input[type="radio"]');
    if (await radioButtons.count() > 0) {
      await radioButtons.first().click();
      const applyBtn = page.locator('button:has-text("Apply")');
      await applyBtn.click();
      await page.waitForTimeout(2000);
    }

    // Step 12: Go to Report
    await page.goto("/report");

    // Step 13: Generate Report
    const generateBtn = page.locator('button:has-text("Generate")');
    if (await generateBtn.count() > 0 && await generateBtn.first().isEnabled()) {
      await generateBtn.first().click();
      await page.waitForTimeout(60000);

      // Verify report generated
      content = await page.content();
      const hasReport = content.includes("Synthesis") ||
                        content.includes("synthesis") ||
                        content.includes("Gaps");
      expect(hasReport).toBe(true);

      // Step 14-15: Export Markdown
      const downloadPromise = page.waitForEvent("download");
      await page.click('button:has-text("Markdown")');
      const download = await downloadPromise;

      // Verify download
      expect(download.suggestedFilename()).toContain(".md");
    }
  });
});

test.describe("TC-6.2: Workflow with Re-ranking", () => {
  test("should handle re-ranking and cluster clearing correctly", async ({ page }) => {
    test.setTimeout(120000);

    // Setup: Search and initial ranking
    await page.goto("/search");
    await page.fill('input[name="query"]', "reinforcement learning");
    await page.fill('input[name="limit"]', "15");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    // Step 2: Cluster papers
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Verify clusters exist
    let content = await page.content();
    expect(content.includes("Cluster") || content.includes("cluster")).toBe(true);

    // Step 3: Change weights
    await page.locator('input[name="weight_rel"]').fill("0.5");
    await page.locator('input[name="weight_rel"]').dispatchEvent("input");
    await page.locator('input[name="weight_recency"]').fill("0.3");
    await page.locator('input[name="weight_recency"]').dispatchEvent("input");
    await page.locator('input[name="weight_cite"]').fill("0.2");
    await page.locator('input[name="weight_cite"]').dispatchEvent("input");

    // Step 4: Re-rank papers
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    // Step 5: Check clusters are cleared
    const clustersContainer = page.locator("#clusters-container");
    const clustersContent = await clustersContainer.textContent();

    // Clusters should be cleared (empty or minimal content)
    expect(clustersContent?.trim().length).toBeLessThan(100);

    // Step 6: Re-cluster
    await page.click("#cluster-btn");
    await page.waitForTimeout(3000);

    // Verify new clusters
    content = await page.content();
    expect(content.includes("Cluster")).toBe(true);

    // Step 7: Complete to report
    await page.goto("/report");
    const generateBtn = page.locator('button:has-text("Generate")');
    if (await generateBtn.count() > 0 && await generateBtn.first().isEnabled()) {
      await generateBtn.first().click();
      await page.waitForTimeout(60000);

      content = await page.content();
      expect(content.includes("synthesis") || content.includes("Synthesis")).toBe(true);
    }
  });
});

test.describe("TC-6.3: Session Persistence", () => {
  test("should maintain state across page navigations", async ({ page }) => {
    // Search for papers
    await page.goto("/search");
    await page.fill('input[name="query"]', "neural networks");
    await page.fill('input[name="limit"]', "10");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    // Navigate away and back
    await page.goto("/rank-cluster");
    await page.goto("/search");

    // Query should still be there
    const queryValue = await page.locator('input[name="query"]').inputValue();
    expect(queryValue).toBe("neural networks");

    // Go to rank-cluster - papers should still be loaded
    await page.goto("/rank-cluster");
    const content = await page.content();
    expect(content.includes("papers") || content.includes("loaded")).toBe(true);
  });

  test("should persist ranking parameters", async ({ page }) => {
    // Setup with ranking
    await page.goto("/search");
    await page.fill('input[name="query"]', "AI research");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="academic"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    // Navigate away and back
    await page.goto("/clarify");
    await page.goto("/rank-cluster");

    // Weights should still be academic preset
    const relValue = await page.locator('input[name="weight_rel"]').inputValue();
    expect(parseFloat(relValue)).toBeCloseTo(0.3, 1);
  });
});

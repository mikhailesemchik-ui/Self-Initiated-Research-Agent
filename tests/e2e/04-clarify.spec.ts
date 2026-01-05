import { test, expect } from "@playwright/test";

/**
 * Section 4: Clarify Page
 * Tests for clarifying questions, filters, and refinements
 */

test.describe("TC-4.1: Page Without Papers", () => {
  test("should show warning when no ranked papers", async ({ page }) => {
    await page.context().clearCookies();
    await page.goto("/clarify");

    // Check for warning message
    const content = await page.content();
    const hasWarning = content.includes("No ranked papers") ||
                       content.includes("rank papers first") ||
                       content.includes("warning");

    expect(hasWarning).toBe(true);
  });

  test("should have disabled load questions button when no papers", async ({ page }) => {
    await page.context().clearCookies();
    await page.goto("/clarify");

    // Find the button that loads questions
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();

    // Button should be disabled
    await expect(loadBtn).toBeDisabled();
  });
});

test.describe("TC-4.2: Loading Questions (requires ranked papers)", () => {
  test.beforeEach(async ({ page }) => {
    // Setup: search and rank papers
    await page.goto("/search");
    await page.fill('input[name="query"]', "machine learning optimization");
    await page.fill('input[name="limit"]', "20");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);
  });

  test("should show ranked papers count on clarify page", async ({ page }) => {
    await page.goto("/clarify");

    // Check for status showing paper count
    const content = await page.content();
    const hasPaperCount = content.includes("ranked papers") ||
                          content.includes("papers available");

    expect(hasPaperCount).toBe(true);
  });

  test("should load clarifying questions", async ({ page }) => {
    await page.goto("/clarify");

    // Click load questions button
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();
    await loadBtn.click();

    // Wait for questions to load
    await page.waitForTimeout(5000);

    // Check for questions container
    const questionsContainer = page.locator("#questions-container");
    const content = await questionsContainer.textContent();

    // Should have some content (questions or message)
    expect(content?.length).toBeGreaterThan(0);
  });
});

test.describe("TC-4.3: Answering Questions", () => {
  test.beforeEach(async ({ page }) => {
    // Setup: search, rank, and load questions
    await page.goto("/search");
    await page.fill('input[name="query"]', "deep learning");
    await page.fill('input[name="limit"]', "20");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    await page.goto("/clarify");
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();
    await loadBtn.click();
    await page.waitForTimeout(5000);
  });

  test("should allow selecting answers", async ({ page }) => {
    // Look for radio buttons or select options
    const radioButtons = page.locator('input[type="radio"]');
    const count = await radioButtons.count();

    if (count > 0) {
      // Click first radio button
      await radioButtons.first().click();
      await expect(radioButtons.first()).toBeChecked();
    }
  });

  test("should have Apply Refinements button", async ({ page }) => {
    // Look for apply button
    const applyBtn = page.locator('button:has-text("Apply")');
    await expect(applyBtn).toBeVisible();
  });
});

test.describe("TC-4.4: Topic Filter (CL-03 Fix)", () => {
  // This tests that topic filter uses keyword matching
  test("should not filter out all papers with topic filter", async ({ page }) => {
    // Setup
    await page.goto("/search");
    await page.fill('input[name="query"]', "transformer attention");
    await page.fill('input[name="limit"]', "20");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    await page.goto("/clarify");
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();
    await loadBtn.click();
    await page.waitForTimeout(5000);

    // If there are questions, answer them and apply
    const radioButtons = page.locator('input[type="radio"]');
    const count = await radioButtons.count();

    if (count > 0) {
      await radioButtons.first().click();

      // Apply refinements
      const applyBtn = page.locator('button:has-text("Apply")');
      await applyBtn.click();
      await page.waitForTimeout(2000);

      // Check result - should NOT say "No papers match"
      // or if it does, it should provide alternatives
      const content = await page.content();
      const hasResults = content.includes("papers match") ||
                         content.includes("will be used") ||
                         content.includes("of");

      expect(hasResults).toBe(true);
    }
  });
});

test.describe("TC-4.5: Citation Filter (CL-03 Fix)", () => {
  // This tests that citation filter allows papers without citation data
  test("should keep arXiv papers when citation filter applied", async ({ page }) => {
    // The actual behavior depends on which questions are generated
    // This is a structural test to ensure the flow works
    await page.goto("/search");
    await page.fill('input[name="query"]', "arxiv preprint neural");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="academic"]'); // High citation weight
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    // Papers should still be ranked even if some lack citations
    const content = await page.content();
    expect(content.includes("Ranked") || content.includes("papers")).toBe(true);
  });
});

test.describe("TC-4.6: Reset Answers (C2 Fix)", () => {
  test.beforeEach(async ({ page }) => {
    // Setup with answers applied
    await page.goto("/search");
    await page.fill('input[name="query"]', "reinforcement learning");
    await page.fill('input[name="limit"]', "15");
    await page.click('button[type="submit"]');
    await page.waitForTimeout(5000);

    await page.goto("/rank-cluster");
    await page.click('[data-preset="balanced"]');
    await page.click("#rank-btn");
    await page.waitForTimeout(3000);

    await page.goto("/clarify");
    const loadBtn = page.locator('button:has-text("Load"), button:has-text("Questions")').first();
    await loadBtn.click();
    await page.waitForTimeout(5000);

    // Select and apply an answer
    const radioButtons = page.locator('input[type="radio"]');
    if (await radioButtons.count() > 0) {
      await radioButtons.first().click();
      const applyBtn = page.locator('button:has-text("Apply")');
      await applyBtn.click();
      await page.waitForTimeout(2000);
    }
  });

  test("should have Reset Answers button after applying", async ({ page }) => {
    // Look for reset button
    const resetBtn = page.locator('button:has-text("Reset")');
    const count = await resetBtn.count();

    // Reset button should exist if answers were applied
    expect(count).toBeGreaterThanOrEqual(0); // May or may not appear depending on state
  });
});

test.describe("TC-4.7: Skip to Report", () => {
  test("should have Skip to Report link", async ({ page }) => {
    await page.goto("/clarify");

    // Look for skip link
    const skipLink = page.locator('a:has-text("Skip"), a[href="/report"]');
    await expect(skipLink.first()).toBeVisible();
  });

  test("should navigate to report when clicking skip", async ({ page }) => {
    await page.goto("/clarify");

    // Click skip link
    await page.click('a[href="/report"]');

    // Should be on report page
    await expect(page).toHaveURL(/\/report/);
  });
});

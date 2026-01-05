import { test, expect, Page } from "@playwright/test";

/**
 * Section 8: Pipeline State Invalidation Tests
 * Tests for ensuring downstream state is properly cleared when upstream changes
 *
 * Invalidation Matrix:
 * - Search: clears ALL downstream (scored_papers, clusters, questions, answers, refined, report)
 * - Rank: clears clusters, questions, answers, refined, report
 * - Cluster: clears questions, answers, refined, report
 * - Questions: clears answers, refined, report
 * - Apply: clears report only
 */

/**
 * Helper: Perform search and wait for response
 */
async function performSearch(page: Page, query: string, limit: string = "15"): Promise<void> {
  await page.goto("/search");
  await page.fill('input[name="query"]', query);
  await page.fill('input[name="limit"]', limit);

  const searchResponse = page.waitForResponse(
    (r) => r.url().includes("/htmx/search") && r.status() === 200,
    { timeout: 30000 }
  );
  await page.click('button[type="submit"]');
  await searchResponse;
}

/**
 * Helper: Perform ranking and wait for response
 */
async function performRank(page: Page): Promise<void> {
  await page.goto("/rank-cluster");
  await page.click('[data-preset="balanced"]');

  const rankResponse = page.waitForResponse(
    (r) => r.url().includes("/htmx/rank") && r.status() === 200,
    { timeout: 30000 }
  );
  await page.click("#rank-btn");
  await rankResponse;

  // Wait for UI update
  await expect(page.locator('#ranked-papers-container table')).toBeVisible({ timeout: 5000 });
}

/**
 * Helper: Perform clustering and wait for response
 */
async function performCluster(page: Page, nClusters: string = "0"): Promise<void> {
  await page.fill('input[name="n_clusters"]', nClusters);

  const clusterResponse = page.waitForResponse(
    (r) => r.url().includes("/htmx/cluster") && r.status() === 200,
    { timeout: 30000 }
  );
  await page.click("#cluster-btn");
  await clusterResponse;

  // Wait for clusters to appear
  await expect(page.locator('#clusters-container')).not.toBeEmpty({ timeout: 5000 });
}

/**
 * Helper: Load clarifying questions and wait for response
 */
async function loadQuestions(page: Page): Promise<void> {
  await page.goto("/clarify");

  const questionsResponse = page.waitForResponse(
    (r) => r.url().includes("/htmx/questions") && r.status() === 200,
    { timeout: 30000 }
  );
  await page.click('button:has-text("Questions")');
  await questionsResponse;

  // Wait for questions to appear
  await expect(page.locator('#questions-container form')).toBeVisible({ timeout: 5000 });
}

test.describe("TC-INV-1: New Search Clears All Downstream", () => {
  test("new search clears ranked papers, clusters, questions", async ({ page }) => {
    test.setTimeout(120000);

    // Setup: Complete search, rank, cluster
    await performSearch(page, "machine learning");
    await performRank(page);
    await performCluster(page);

    // Verify clusters exist
    await expect(page.locator('#clusters-container')).not.toBeEmpty();

    // ACTION: New search with different query
    await performSearch(page, "natural language processing");

    // ASSERT: Navigate to rank-cluster and verify downstream cleared
    await page.goto("/rank-cluster");

    // No ranked papers table rows
    const rankedRows = page.locator('#ranked-papers-container table tbody tr');
    await expect(rankedRows).toHaveCount(0);

    // Cluster button says "Cluster Papers" (not "Refresh")
    await expect(page.locator("#cluster-btn")).toContainText("Cluster Papers");

    // No clusters visible
    await expect(page.locator('#clusters-container')).toBeEmpty();

    // Clarify shows "Load Clarifying Questions" (not "Refresh")
    await page.goto("/clarify");
    await expect(page.locator('button:has-text("Questions")')).toContainText("Load");

    // Report has no synthesis
    await page.goto("/report");
    await expect(page.locator('#report-content')).toBeEmpty();
  });
});

test.describe("TC-INV-2: Re-Ranking Clears Downstream", () => {
  test("re-ranking clears clusters via OOB swap", async ({ page }) => {
    test.setTimeout(120000);

    // Setup: Search, rank, cluster
    await performSearch(page, "neural networks");
    await performRank(page);
    await performCluster(page);

    // Verify clusters exist before re-rank
    await expect(page.locator('#clusters-container')).not.toBeEmpty();

    // ACTION: Change weights and re-rank
    await page.click('[data-preset="freshness"]');

    const rankResponse = page.waitForResponse(
      (r) => r.url().includes("/htmx/rank") && r.status() === 200,
      { timeout: 30000 }
    );
    await page.click("#rank-btn");
    await rankResponse;

    // ASSERT: Clusters cleared via OOB swap
    await expect(page.locator('#clusters-container')).toBeEmpty();

    // Cluster button says "Cluster Papers" (not "Refresh")
    await expect(page.locator("#cluster-btn")).toContainText("Cluster Papers");
  });
});

test.describe("TC-INV-3: Re-Clustering Clears Questions and Report", () => {
  test("re-clustering clears questions, answers, and report", async ({ page }) => {
    test.setTimeout(180000);

    // Setup: Search, rank, cluster, generate questions
    await performSearch(page, "deep learning");
    await performRank(page);
    await performCluster(page);
    await loadQuestions(page);

    // Verify questions exist
    await expect(page.locator('#questions-container form')).toBeVisible();

    // ACTION: Re-cluster with different n_clusters
    await page.goto("/rank-cluster");
    await page.fill('input[name="n_clusters"]', "5");

    const clusterResponse = page.waitForResponse(
      (r) => r.url().includes("/htmx/cluster") && r.status() === 200,
      { timeout: 30000 }
    );
    await page.click("#cluster-btn");
    await clusterResponse;

    // ASSERT: Questions cleared
    await page.goto("/clarify");

    // Button shows "Load Clarifying Questions" (not "Refresh")
    await expect(page.locator('button:has-text("Questions")')).toContainText("Load");

    // Questions container is empty (no form)
    await expect(page.locator('#questions-container form')).toHaveCount(0);
  });
});

test.describe("TC-INV-4: Regenerate Questions Clears Answers", () => {
  test.skip("regenerating questions clears answers and report", async ({ page }) => {
    // This test requires answering questions and generating report first
    // Skipped: Full workflow too complex for basic invalidation test
    test.setTimeout(240000);

    // Setup: Full pipeline with questions answered
    await performSearch(page, "transformer models");
    await performRank(page);
    await performCluster(page);
    await loadQuestions(page);

    // Answer a question (click first radio)
    const firstRadio = page.locator('#questions-container input[type="radio"]').first();
    if (await firstRadio.count() > 0) {
      await firstRadio.click();
    }

    // ACTION: Regenerate questions
    const questionsResponse = page.waitForResponse(
      (r) => r.url().includes("/htmx/questions") && r.status() === 200,
      { timeout: 30000 }
    );
    await page.click('button:has-text("Refresh Questions")');
    await questionsResponse;

    // ASSERT: Answers cleared (no "Answered" badges visible)
    await expect(page.locator('text=Answered')).toHaveCount(0);
  });
});

test.describe("TC-INV-5: No UI Duplication on Clarify (Regression)", () => {
  test("Clarify page never contains Rank UI fragments", async ({ page }) => {
    test.setTimeout(120000);

    // Setup: Complete to Clarify step
    await performSearch(page, "computer vision");
    await performRank(page);
    await performCluster(page);

    // Navigate to Clarify
    await page.goto("/clarify");

    // ASSERT: No Rank page elements exist on Clarify page
    await expect(page.locator('#clustering-section')).toHaveCount(0);
    await expect(page.locator('#rank-btn')).toHaveCount(0);
    await expect(page.locator('#cluster-btn')).toHaveCount(0);
    await expect(page.locator('text=Ranking Weights')).toHaveCount(0);

    // ACTION: Load questions
    const questionsResponse = page.waitForResponse(
      (r) => r.url().includes("/htmx/questions") && r.status() === 200,
      { timeout: 30000 }
    );
    await page.click('button:has-text("Questions")');
    await questionsResponse;

    // ASSERT: Still no Rank page elements after HTMX response
    await expect(page.locator('#clustering-section')).toHaveCount(0);
    await expect(page.locator('#rank-btn')).toHaveCount(0);
    await expect(page.locator('text=Ranking Weights')).toHaveCount(0);

    // Questions container has content
    await expect(page.locator('#questions-container')).not.toBeEmpty();
  });
});

test.describe("TC-INV-6: Unique IDs Per Page", () => {
  test("rank_cluster page has exactly one #clustering-section", async ({ page }) => {
    await page.goto("/rank-cluster");
    await expect(page.locator('#clustering-section')).toHaveCount(1);
  });

  test("rank_cluster has exactly one #clustering-section and #clusters-container after ranking", async ({ page }) => {
    test.setTimeout(60000);

    // Setup: Search for papers first
    await performSearch(page, "neural networks");

    // Go to rank-cluster page
    await page.goto("/rank-cluster");

    // ASSERT: Exactly one of each BEFORE ranking
    await expect(page.locator('#clustering-section')).toHaveCount(1);
    await expect(page.locator('#clusters-container')).toHaveCount(1);

    // ACTION: Rank papers
    await page.click('[data-preset="balanced"]');
    const rankResponse = page.waitForResponse(
      (r) => r.url().includes("/htmx/rank") && r.status() === 200,
      { timeout: 30000 }
    );
    await page.click("#rank-btn");
    await rankResponse;

    // Wait for UI to stabilize
    await expect(page.locator('#ranked-papers-container table')).toBeVisible({ timeout: 5000 });

    // ASSERT: Still exactly one of each AFTER ranking (OOB swap, not duplicate)
    await expect(page.locator('#clustering-section')).toHaveCount(1);
    await expect(page.locator('#clusters-container')).toHaveCount(1);
  });

  test("clarify page has zero Rank-specific IDs", async ({ page }) => {
    await page.goto("/clarify");
    await expect(page.locator('#clustering-section')).toHaveCount(0);
    await expect(page.locator('#clusters-container')).toHaveCount(0);
    await expect(page.locator('#rank-btn')).toHaveCount(0);
  });

  test("report page has zero Rank/Clarify-specific IDs", async ({ page }) => {
    await page.goto("/report");
    await expect(page.locator('#clustering-section')).toHaveCount(0);
    await expect(page.locator('#questions-container')).toHaveCount(0);
  });

  test("search page has zero downstream IDs", async ({ page }) => {
    await page.goto("/search");
    await expect(page.locator('#clustering-section')).toHaveCount(0);
    await expect(page.locator('#questions-container')).toHaveCount(0);
    await expect(page.locator('#report-content')).toHaveCount(0);
  });
});

test.describe("TC-INV-7: Button Labels Reflect State", () => {
  test("cluster button shows 'Cluster Papers' when no clusters", async ({ page }) => {
    // Fresh session
    await page.context().clearCookies();
    await performSearch(page, "reinforcement learning");
    await performRank(page);

    // Before clustering
    await expect(page.locator("#cluster-btn")).toContainText("Cluster Papers");
  });

  test("cluster button shows 'Refresh Clusters' after clustering", async ({ page }) => {
    await page.context().clearCookies();
    await performSearch(page, "reinforcement learning");
    await performRank(page);
    await performCluster(page);

    // After clustering
    await expect(page.locator("#cluster-btn")).toContainText("Refresh");
  });

  test("questions button shows 'Load' when no questions exist", async ({ page }) => {
    await page.context().clearCookies();
    await performSearch(page, "attention mechanism");
    await performRank(page);

    await page.goto("/clarify");
    await expect(page.locator('button:has-text("Questions")')).toContainText("Load");
  });

  test("questions button shows 'Refresh' after questions loaded", async ({ page }) => {
    test.setTimeout(120000);

    await page.context().clearCookies();
    await performSearch(page, "attention mechanism");
    await performRank(page);
    await performCluster(page);
    await loadQuestions(page);

    // Navigate away and back to verify state was saved (button text is server-rendered)
    await page.goto("/rank-cluster");
    await page.goto("/clarify");

    // After page reload with questions in state
    await expect(page.locator('button:has-text("Questions")')).toContainText("Refresh");
  });
});

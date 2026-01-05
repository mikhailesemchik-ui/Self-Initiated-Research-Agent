# E2E Testing Guide

## Quick Start

### 1. Install (one-time setup)
```bash
cd "D:\new_life\Self-Initiated Research Agent"
npm install
npx playwright install chromium
```

### 2. Run Tests
```bash
npm test                    # Run all tests (auto-starts server)
npm run test:headed         # Run with visible browser
npm run test:ui             # Interactive mode (best for debugging)
npm run test:report         # View HTML report after tests
```

---

## Run Specific Tests

```bash
npx playwright test 01-navigation.spec.ts   # Navigation only
npx playwright test 02-search.spec.ts       # Search only
npx playwright test 03-rank-cluster.spec.ts # Rank & Cluster only
npx playwright test 04-clarify.spec.ts      # Clarify only
npx playwright test 05-report.spec.ts       # Report only
npx playwright test 06-e2e-workflow.spec.ts # Full workflows
npx playwright test 07-error-handling.spec.ts # Error handling
```

---

## View Results

After tests complete:
```bash
npm run test:report
```

Opens browser with:
- Pass/fail status
- Screenshots on failure
- Videos and traces

---

## Debugging Failed Tests

```bash
# Run specific failed test with debugger
npx playwright test "test name" --debug

# Or use interactive UI
npm run test:ui
```

---

## Test Files Overview

| File | What it tests |
|------|---------------|
| `01-navigation` | Links, redirects, responsive layout |
| `02-search` | Search form, validation, results |
| `03-rank-cluster` | Weights, presets, ranking, clustering |
| `04-clarify` | Questions, filters, CL-03 fix |
| `05-report` | Generation, export, RP-03/RP-05 fixes |
| `06-e2e-workflow` | Complete user journeys |
| `07-error-handling` | Edge cases, invalid inputs |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Server won't start | Kill process on port 8000 |
| Browser not found | `npx playwright install chromium` |
| Tests timeout | Server might not be running |
| Stale session | Tests auto-clear cookies |

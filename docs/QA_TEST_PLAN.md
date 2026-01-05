# Research Agent - QA Test Plan

## Overview

This document provides step-by-step instructions for manually testing the Research Agent web application. Follow each test case, record results, and document any bugs found.

**Application URL**: `http://localhost:8000`
**Test Date**: _______________
**Tester Name**: _______________
**Browser/Version**: _______________

---

## Pre-Test Setup

### 1. Start the Application
```bash
cd "D:\new_life\Self-Initiated Research Agent"
uv run uvicorn research_agent.main:app --host 0.0.0.0 --port 8000
```

### 2. Verify Server is Running
- Open browser and navigate to `http://localhost:8000`
- You should be redirected to `/search`

### 3. Clear Browser State (Recommended)
- Clear cookies for localhost
- Or use Incognito/Private browsing mode

---

## Test Cases

### Section 1: Navigation & Layout

#### TC-1.1: Root Redirect
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Navigate to `http://localhost:8000/` | Redirects to `/search` | | |
| 2 | Check URL in address bar | Shows `http://localhost:8000/search` | | |

#### TC-1.2: Navigation Links
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Look at top navigation bar | Should see: Search, Rank & Cluster, Clarify, Report | | |
| 2 | Click "Rank & Cluster" link | Navigates to `/rank-cluster` | | |
| 3 | Click "Clarify" link | Navigates to `/clarify` | | |
| 4 | Click "Report" link | Navigates to `/report` | | |
| 5 | Click "Search" link | Navigates to `/search` | | |

#### TC-1.3: Page Titles
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Go to `/search` | Browser tab shows "Research Agent" | | |
| 2 | Go to `/rank-cluster` | Browser tab shows "Rank & Cluster" | | |
| 3 | Go to `/clarify` | Browser tab shows "Clarify" | | |
| 4 | Go to `/report` | Browser tab shows "Report" | | |

#### TC-1.4: Responsive Layout
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Resize browser to mobile width (~375px) | Layout adjusts, no horizontal scrolling | | |
| 2 | Resize browser to tablet width (~768px) | Layout adjusts appropriately | | |
| 3 | Resize browser to desktop width (~1200px) | Full layout displayed | | |

---

### Section 2: Search Page (`/search`)

#### TC-2.1: Search Form Elements
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Navigate to `/search` | Page loads with search form | | |
| 2 | Check for query input field | Text input present, placeholder visible | | |
| 3 | Check for year range fields | Min year and Max year inputs visible | | |
| 4 | Check default year values | Min: 2020, Max: 2024 | | |
| 5 | Check for limit field | Number input present, default value shown | | |
| 6 | Check for Search button | Button visible with text "Search Papers" | | |

#### TC-2.2: Empty Search Validation
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Leave query field empty | Field is empty | | |
| 2 | Click Search button | Error message or validation shown | | |

#### TC-2.3: Successful Search
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Enter "machine learning" in query | Text appears in input | | |
| 2 | Set year range: 2022-2024 | Years updated | | |
| 3 | Set limit to 20 | Limit updated | | |
| 4 | Click Search button | Loading indicator appears | | |
| 5 | Wait for results | Papers grid displays with results | | |
| 6 | Check source status banner | Shows arXiv/OpenAlex/S2 status | | |
| 7 | Count displayed papers | Should show up to 20 papers | | |

#### TC-2.4: Search Results Display
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After successful search | Paper cards displayed in grid | | |
| 2 | Check each paper card | Title, authors, year visible | | |
| 3 | Check paper links | Clicking opens paper URL in new tab | | |
| 4 | Check source badges | Source (arXiv/OpenAlex) shown on cards | | |

#### TC-2.5: Source Status Messages
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Check arXiv status | Shows "found X papers" or error | | |
| 2 | Check OpenAlex status | Shows status message | | |
| 3 | Check Semantic Scholar status | Shows "skipped" or "unavailable" | | |

---

### Section 3: Rank & Cluster Page (`/rank-cluster`)

#### TC-3.1: Page Without Papers
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Clear session (new incognito window) | Fresh session | | |
| 2 | Navigate directly to `/rank-cluster` | Page loads | | |
| 3 | Check status banner | Warning: "No papers loaded" with link to search | | |
| 4 | Check Rank button state | Button should be disabled | | |

#### TC-3.2: Weight Sliders
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After search, go to `/rank-cluster` | Page loads with papers message | | |
| 2 | Check Relevance slider | Shows percentage, movable | | |
| 3 | Check Recency slider | Shows percentage, movable | | |
| 4 | Check Citations slider | Shows percentage, movable | | |
| 5 | Move Relevance to 80% | Percentage updates to 80% | | |
| 6 | Check total display | Total shows sum of all weights | | |

#### TC-3.3: Weight Validation (Critical)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Set weights: 40%, 40%, 40% | Total shows 120% | | |
| 2 | Check error message | "Weights must sum to 100%" shown | | |
| 3 | Check Rank button | Button should be disabled | | |
| 4 | Check Normalize button | "Normalize to 100%" button visible | | |
| 5 | Click Normalize button | Weights adjust to sum to 100% | | |
| 6 | Check Rank button | Button should be enabled | | |

#### TC-3.4: Preset Buttons
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Click "Balanced" preset | Weights: 60%, 20%, 20% | | |
| 2 | Check preset highlight | Balanced button has ring/highlight | | |
| 3 | Click "Freshness" preset | Weights: 40%, 50%, 10% | | |
| 4 | Click "Academic" preset | Weights: 30%, 20%, 50% | | |
| 5 | Click "Exploratory" preset | Weights: 50%, 30%, 20% | | |
| 6 | Manually adjust a slider | Preset label changes to "Custom" | | |

#### TC-3.5: Ranking Papers
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Ensure papers are loaded | Status shows paper count | | |
| 2 | Set weights to valid values (sum=100%) | Weights set | | |
| 3 | Set Top K to 15 | Value updated | | |
| 4 | Click "Rank Papers" button | Loading indicator spins | | |
| 5 | Wait for results | Ranked papers table appears | | |
| 6 | Check table columns | Rank, Title, Year, Citations, Score visible | | |
| 7 | Check paper count | Shows "Top 15 Papers" | | |
| 8 | Check score column | Scores shown, highest first | | |

#### TC-3.6: Clustering Section
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Before ranking | Cluster button should be disabled | | |
| 2 | After ranking | Cluster button becomes enabled | | |
| 3 | Check status message | "X ranked papers ready for clustering" | | |
| 4 | Set clusters to 0 (auto) | Input shows 0 | | |
| 5 | Click "Cluster Papers" | Loading indicator spins | | |
| 6 | Wait for results | Cluster cards appear | | |
| 7 | Check cluster cards | Label, paper count, paper titles shown | | |

#### TC-3.7: Re-Clustering (C-04 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After initial clustering | Clusters displayed | | |
| 2 | Check button text | Should say "Refresh Clusters" | | |
| 3 | Change n_clusters to 3 | Value updated | | |
| 4 | Click "Refresh Clusters" | New clusters generated | | |
| 5 | Check cluster count | Should show 3 clusters | | |

#### TC-3.8: Dirty State Tracking (R4 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After clustering | Clusters visible | | |
| 2 | Change a weight slider | Weight changes | | |
| 3 | Check cluster button | Should be disabled | | |
| 4 | Check warning message | Orange warning about re-ranking | | |
| 5 | Click "Rank Papers" | Re-ranking occurs | | |
| 6 | Check clusters container | Clusters should be cleared | | |
| 7 | Check cluster button | Button enabled, says "Cluster Papers" | | |

---

### Section 4: Clarify Page (`/clarify`)

#### TC-4.1: Page Without Papers
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Clear session (new incognito window) | Fresh session | | |
| 2 | Navigate directly to `/clarify` | Page loads | | |
| 3 | Check status banner | Warning about no ranked papers | | |
| 4 | Check Load Questions button | Button should be disabled | | |

#### TC-4.2: Loading Questions
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Complete search and ranking first | Papers ranked | | |
| 2 | Navigate to `/clarify` | Page loads | | |
| 3 | Check status banner | Shows ranked paper count | | |
| 4 | Click "Load Clarifying Questions" | Loading indicator spins | | |
| 5 | Wait for questions | Question cards appear | | |
| 6 | Check question format | Multiple choice options visible | | |

#### TC-4.3: Answering Questions
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After questions loaded | Questions displayed | | |
| 2 | Select an answer for each question | Radio buttons selectable | | |
| 3 | Check Apply button | Button visible | | |
| 4 | Click "Apply Refinements" | Loading occurs | | |
| 5 | Check result message | Shows "X of Y papers match" | | |

#### TC-4.4: Topic Filter (CL-03 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | If topic filter question appears | Select a specific topic | | |
| 2 | Apply refinements | Filter applied | | |
| 3 | Check result | Papers matching topic keywords shown | | |
| 4 | Note: Keywords >=3 chars matched | Should not filter out all papers | | |

#### TC-4.5: Citation Filter (CL-03 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | If citation filter appears | Select high citations option | | |
| 2 | Apply refinements | Filter applied | | |
| 3 | Check result | Papers with citations OR no citation data kept | | |
| 4 | Note: arXiv papers without citations | Should NOT be filtered out | | |

#### TC-4.6: Reset Answers (C2 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After applying refinements | Status shows filtered count | | |
| 2 | Check for Reset button | "Reset Answers" button visible | | |
| 3 | Click "Reset Answers" | Answers cleared | | |
| 4 | Check status | Reset confirmation message | | |

#### TC-4.7: Skip to Report
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Look for Skip link | "Skip to Report" link visible | | |
| 2 | Click Skip link | Navigates to `/report` | | |

---

### Section 5: Report Page (`/report`)

#### TC-5.1: Page Without Papers
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Clear session (new incognito window) | Fresh session | | |
| 2 | Navigate directly to `/report` | Page loads | | |
| 3 | Check status banner | Warning about no papers | | |
| 4 | Check Generate button | Button should be disabled | | |

#### TC-5.2: Generate Report
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Complete full workflow (search->rank->clarify) | Ready for report | | |
| 2 | Navigate to `/report` | Page loads | | |
| 3 | Check status banner | Shows paper/cluster count | | |
| 4 | Click "Generate Report" | Loading indicator spins | | |
| 5 | Wait for report (may take 30-60s) | Synthesis and gaps appear | | |
| 6 | Check synthesis section | Markdown-formatted text | | |
| 7 | Check gaps section | Research gaps listed | | |

#### TC-5.3: Auto-Clustering (P2 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Skip clustering step (rank only) | No clusters created | | |
| 2 | Generate report | Report generated | | |
| 3 | Check auto-cluster notification | Blue banner about auto-clustering | | |
| 4 | Check cluster count mentioned | Shows how many clusters created | | |

#### TC-5.4: Export Buttons
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | After report generated | Export section visible | | |
| 2 | Click "Markdown" export | File downloads as .md | | |
| 3 | Open downloaded file | Contains synthesis content | | |
| 4 | Click "CSV" export | File downloads as .csv | | |
| 5 | Open downloaded file | Contains paper data | | |
| 6 | Click "PDF" export | File downloads as .pdf | | |
| 7 | Open downloaded file | Contains formatted report | | |

#### TC-5.5: Export Correct Papers (RP-05 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Generate report with 10 papers | Report shows 10 papers | | |
| 2 | Export CSV | Download file | | |
| 3 | Check CSV row count | Should have 10 papers (+ header) | | |
| 4 | Go back and re-rank with different params | New ranking done | | |
| 5 | Without regenerating report, export again | Should still have original 10 papers | | |

#### TC-5.6: Report History
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Generate first report | Report displayed | | |
| 2 | Check "Previous Reports" section | Section appears below | | |
| 3 | Go back, change query, generate again | Second report created | | |
| 4 | Check history | Both reports in history | | |
| 5 | Click on first report card | Report restored | | |
| 6 | Check synthesis content | Shows original first report | | |

#### TC-5.7: Restore Report (RP-03 Fix)
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Generate report with Query A (15 papers) | Report generated | | |
| 2 | Change query to B, rank, generate | New report (10 papers) | | |
| 3 | Click on first report in history | Report A restored | | |
| 4 | Check status banner | Should show "15 papers" | | |
| 5 | Export CSV | Download file | | |
| 6 | Check CSV | Should have 15 papers from Query A | | |

---

### Section 6: End-to-End Workflow

#### TC-6.1: Complete Happy Path
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Start fresh session | New incognito window | | |
| 2 | Search "deep learning transformers" | Papers found | | |
| 3 | Go to Rank & Cluster | Page loads with papers | | |
| 4 | Set Academic preset | Weights set | | |
| 5 | Set Top K = 20 | Value set | | |
| 6 | Click Rank Papers | Papers ranked | | |
| 7 | Set clusters = 4 | Value set | | |
| 8 | Click Cluster Papers | 4 clusters created | | |
| 9 | Go to Clarify | Questions loaded | | |
| 10 | Answer questions | Answers selected | | |
| 11 | Apply Refinements | Papers filtered | | |
| 12 | Go to Report | Page loads | | |
| 13 | Generate Report | Synthesis generated | | |
| 14 | Export Markdown | File downloads | | |
| 15 | Check downloaded file | Contains correct content | | |

#### TC-6.2: Workflow with Re-ranking
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Complete search and initial ranking | Papers ranked | | |
| 2 | Cluster papers | Clusters created | | |
| 3 | Go back and change weights | Weights changed | | |
| 4 | Re-rank papers | New ranking | | |
| 5 | Check clusters | Clusters should be cleared | | |
| 6 | Re-cluster | New clusters generated | | |
| 7 | Complete to report | Report generated correctly | | |

---

### Section 7: Error Handling

#### TC-7.1: Network Error Simulation
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Disconnect from internet | Network disabled | | |
| 2 | Try to search | Error message displayed | | |
| 3 | Reconnect to internet | Network restored | | |
| 4 | Try search again | Search works | | |

#### TC-7.2: Invalid Input Handling
| Step | Action | Expected Result | Pass/Fail | Notes |
|------|--------|-----------------|-----------|-------|
| 1 | Enter year_min > year_max | Invalid range | | |
| 2 | Submit search | Error or no results message | | |
| 3 | Set limit to 0 | Invalid limit | | |
| 4 | Submit search | Error handling | | |

---

## Bug Report Template

For each bug found, fill out the following:

### Bug #___

**Severity**: [ ] Critical [ ] Major [ ] Minor [ ] Cosmetic

**Test Case**: TC-___

**Summary**: (One-line description)

**Steps to Reproduce**:
1.
2.
3.

**Expected Result**:

**Actual Result**:

**Screenshot/Video**: (Attach if available)

**Browser/Environment**:

**Additional Notes**:

---

## Summary

### Test Results Summary

| Section | Total Tests | Passed | Failed | Blocked |
|---------|-------------|--------|--------|---------|
| 1. Navigation & Layout | 4 | | | |
| 2. Search Page | 5 | | | |
| 3. Rank & Cluster Page | 8 | | | |
| 4. Clarify Page | 7 | | | |
| 5. Report Page | 7 | | | |
| 6. End-to-End Workflow | 2 | | | |
| 7. Error Handling | 2 | | | |
| **TOTAL** | **35** | | | |

### Bugs Found

| Bug # | Severity | Test Case | Summary | Status |
|-------|----------|-----------|---------|--------|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |

### Sign-off

**Tester**: _______________
**Date**: _______________
**Overall Assessment**: [ ] Pass [ ] Fail [ ] Pass with Issues

**Notes**:

---

## Appendix: Quick Reference

### Key Bug Fixes to Verify

| ID | Issue | How to Test |
|----|-------|-------------|
| CL-03 | Citation filter removes arXiv papers | Select high citations in Clarify, verify arXiv papers kept |
| CL-03 | Topic filter too strict | Select topic, verify papers with matching keywords kept |
| RP-05 | Export downloads wrong report | Generate report, re-rank without regenerating, export should have original papers |
| RP-03 | Restored report uses stale state | Restore old report, export should have that report's papers |
| C-04 | Re-cluster button doesn't work | After clustering, button should say "Refresh Clusters" |
| C-05 | State desync after navigation | After any action, UI should match actual state |
| R1-R4 | Weight validation issues | Weights must sum to 100%, normalize button works |

### Common Issues Checklist

- [ ] All pages load without errors
- [ ] No JavaScript console errors
- [ ] Loading indicators appear during async operations
- [ ] Error messages are user-friendly
- [ ] Navigation works in all directions
- [ ] Session state persists across page reloads
- [ ] Export files contain correct data

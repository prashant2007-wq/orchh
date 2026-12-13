# Campaign Budget & Creative Review Agent

## Overview
This solution implements an evidence-grounded, multimodal AI agent and automated evaluator for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

### Architecture
- **`code/tools/db_tools.py`**: Read-only SQLite and campaign brief retrieval with strict `reported_on <= as_of` and `effective_on <= as_of` cutoffs.
- **`code/tools/media_tool.py` & `code/tools/preindex_media.py`**: Multimodal creative inspection for `.jpg` images and `.mp4` videos via Gemini VLM, extracting scene descriptions, on-screen text, CTAs, and timestamped video breakdowns cached in `code/cache/media_index.json`.
- **`code/tools/evidence_builder.py`**: Aggregates cutoff-verified delivery, outcome, secondary, ad-limit, A/B comparison, and video-segment metrics into a structured Evidence Pack per `case_id`.
- **`code/prompts/planner_prompt.py` & `code/agent.py`**: Gemini-powered agent that synthesizes the Evidence Pack, creative insights, and A/B comparisons into a structured JSON campaign plan, then runs a deterministic guardrail check (`code/verifier.py`) with self-correction if any budget, eligibility, cap, or secondary-limit violation occurs.
- **`code/evaluation/main.py`**: Evaluates all scored cases across **Evidence**, **Reasoning**, and **Decision**, producing `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup & Prerequisites
- Python 3.10+ (standard library only; no external Python packages required).
- `gemini` CLI authenticated on `PATH` (used for LLM planning and multimodal media inspection).

## Reproduce `output.csv` and Evaluation Reports
From the repository root:

```bash
# 1. (Optional) Pre-index all 88 creative media files
python3 code/tools/preindex_media.py

# 2. Run the agent on the 37 sample requests (optional validation)
python3 code/main.py --sample --workers 10

# 3. Run the full 500-case scored dataset and write output.csv at repo root
python3 code/main.py --workers 10 --resume

# 4. Run the evaluator to generate code/evaluation/evaluation.md and code/evaluation/usage_report.md
python3 code/evaluation/main.py
```

## Comparisons, Evaluation, and Nondeterminism
- **A/B Comparisons**: Completed comparisons (`ab_tests.sqlite` with `reported_on <= as_of`) are aggregated across all assigned deliveries per arm and reported with `status: "analyzed"`. When evidence is pending/missing or the request asks for a follow-up test, the agent proposes a structured `status: "proposed"` design with `arms`, `varied`, `held_fixed`, `decision_rule`, and (when specified) `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
- **Evaluator**: Checks (1) Evidence retrieval & citation presence, (2) Reasoning alignment between `decision_metrics_json` / `comparisons_json` and cutoff-verified records, and (3) Decision compliance with scope eligibility, spend caps, secondary metric limits, and exact budget reconciliation.
- **Nondeterminism**: LLM generation (`gemini-2.5-flash`) is slightly nondeterministic in phrasing (`rationale`, `detail`, `proposed_change`), while all numerical metrics, cutoffs, eligibility checks, and budget reconciliations are deterministically verified by `code/verifier.py`.

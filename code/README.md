# AI Marketing Budget Optimization Agent

Solution for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

## Setup & Installation

1. Ensure Python 3.11+ is installed.
2. Install dependencies from `code/requirements.txt`:

```bash
pip install -r code/requirements.txt
```

3. (Optional) Configure an LLM provider by copying `code/.env.example` to `code/.env` and setting `OPENAI_API_KEY` (or `GEMINI_API_KEY` / `OPENAI_BASE_URL`).
   - When an API key is configured, the agent executes a live multi-turn OpenAI-compatible tool-calling loop with multimodal vision inspection for creative clearances and an optional LLM qualitative evaluator judge.
   - When no API key is present, the system automatically enters `local-deterministic-fallback` mode, executes all deterministic retrieval, CV/video-segment inspection, A/B analysis, and constrained optimization locally, and transparently logs `0` external API tokens and `$0.00` cost in `evaluation/usage_report.md`.

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
python code/main.py
```

Or from inside `code/`:

```bash
python main.py
```

This single command:
1. Discovers and validates all inputs under `dataset/` (500 scored requests, 30 campaign briefs, 8 SQLite databases, and media assets).
2. Runs the agent pipeline across all 500 scored requests, saving per-case traces to `code/evaluation/traces/`.
3. Validates every budget, scope cap, ad limit, eligibility, creative clearance, and protected secondary metric constraint independently in Python.
4. Evaluates all 500 generated plans and writes:
   - `output.csv` at the repository root
   - `code/evaluation/evaluation.md`
   - `code/evaluation/evaluation_report.json`
   - `code/evaluation/usage_report.md`

To run the automated `pytest` suite:

```bash
pytest code/evaluation -v
```

To re-run only the standalone evaluator against an existing `output.csv`:

```bash
python code/evaluation/main.py
```

## Architecture

- `code/agent/data_loader.py`: Validates files/columns, detects duplicate IDs, parses 30 Markdown campaign briefs, indexes all 8 SQLite tables, and verifies media asset paths (including multi-line carousel paths).
- `code/agent/client_retrieval.py`: Tool A — retrieves client briefs, budgets, objectives, secondary metric rules, scope eligibility/caps, `as_of`-filtered `ad_limits`, and signed contribution/reservation terms.
- `code/agent/performance_analyzer.py`: Tool B — enforces `as_of` cutoff filtering, selects authoritative signed/reconciled outcome reports over dashboard placeholders, handles pending/zero reports without division by zero, computes funnel & objective metrics, and flags small samples.
- `code/agent/creative_analyzer.py`: Tool C — inspects ad copy, CTAs, Pillow/OpenCV visual features, video segment engagement & frame characteristics at exact millisecond windows, and optional Vision LLM checks.
- `code/agent/comparison_engine.py`: Tool D — evaluates completed `ab_tests` (checking arm pooling validity and multi-variable confounding) and computes cost, sample capacity, and delivery+review deadline feasibility for proposed tests.
- `code/agent/budget_optimizer.py`: Constrained allocator supporting `cost_per_outcome`, `net_value`, and `max_confirmed_outcomes` (including mutually exclusive full-block reservations) plus an independent deterministic constraint verifier.
- `code/agent/decision_engine.py` & `code/agent/agent.py`: Tool-calling LLM reasoning loop (with Pydantic validation & retry recovery) and explicit deterministic fallback orchestration.
- `code/evaluation/evaluator.py`: Deterministic verification of retrieval, recalculated metrics, hard constraints, and optional LLM qualitative judge (hard constraint failures cannot be overridden).

## How Comparisons & Evaluation Work

- **Completed A/B comparisons**: Joined via `delivery_id` at `reported_on <= as_of`. Multi-delivery arms are pooled only when `assignment_method` and scope eligibility confirm no overlap or cross-list contamination; otherwise deliveries are evaluated separately and non-poolability is documented.
- **Proposed tests**: Parsed from request prompts and `ad_limits` quotes (per-arm media floor + one-time setup fees, sample minimums/daily capacity, delivery + review days) and checked against post-rollout `unallocated_budget_usd` and the test deadline (`fits_budget`, `fits_deadline`).
- **Evaluator**: Checks citation validity against `as_of`, independently recalculates primary and secondary metrics, verifies exact budget reconciliation (`allocations + unallocated == budget`), scope/ad caps, creative clearances, and secondary metric operators (`<=` / `>=`).

## Model Costs & Nondeterminism

- In `local-deterministic-fallback` mode, execution is 100% deterministic with `$0.00` external API cost.
- When using an external LLM (`temperature=0.0`), minor phrasing nondeterminism may occur in `rationale` and qualitative descriptions, while all allocations and numerical constraints remain deterministically verified by Python. Exact token counts and estimated costs for the run are recorded in `code/evaluation/usage_report.md`.

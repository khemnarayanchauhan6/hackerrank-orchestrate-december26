# Data Dictionary · HackerRank Orchestrate December 2026

All source datasets reside under `dataset/` and are never modified by the solution.

## 1. CSV Inputs & Reference Files

### `dataset/marketing_requests.csv` (500 scored requests) & `dataset/sample_marketing_requests.csv` (37 worked sample requests)
- `case_id` (TEXT, PK): Unique request identifier (`case_01`..`case_637`).
- `campaign_id` (TEXT, FK -> `ads.campaign_id` & `campaign_briefs/`): Client campaign identifier (`campaign_01`..`campaign_30`).
- `question` (TEXT): Natural-language client request describing constraints, special economics, creative/comparison questions, and qualifying outcome definitions.
- `as_of` (DATE ISO `YYYY-MM-DD`): Evidence cutoff date. Records with `reported_on > as_of` or `effective_on > as_of` MUST NOT be used.
- `decision_deadline` (DATE ISO `YYYY-MM-DD`): Latest decision date for the request.
- `budget_usd` (REAL): Remaining budget in USD available to allocate (or `$0` for test-design-only requests).
- `objective` (TEXT): One of `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`.
- `success_event` (TEXT): Canonical qualifying outcome event name in `outcome_reports.event`.
- `outcome_value_usd` (REAL, nullable): Per-outcome contribution/value in USD (may also be specified per-ad in `question` or `ad_limits.reason`).
- `incentive_cost_usd` (REAL, nullable): Per-outcome offer credit / incentive cost in USD to subtract from contribution.
- `secondary_metric` (TEXT): Protected metric name matching `secondary_reports.metric`.
- `secondary_operator` (TEXT): `<=` or `>=`.
- `secondary_limit_pct` (REAL): Threshold percentage (0–100 scale, e.g. `10` means `10%`).

### `dataset/campaign_briefs/*.md` (30 files)
Markdown documents containing `Campaign ID`, campaign overview, success criteria (`Primary metric`, `Qualifying outcome`), `Total budget`, `Testing allowance`, and `Decision deadline`.

### `dataset/output.csv` & `dataset/sample_output.csv`
Exact required output schema (8 columns):
1. `case_id`
2. `allocations_json` (JSON array of `{ad_variant_id, scope: {scope_id}, allocation_usd}`)
3. `unallocated_budget_usd` (numeric USD remaining after `allocations_json`)
4. `decision_metrics_json` (JSON array of `{ad_variant_id, scope: {scope_id}, spend_usd?, qualifying_outcomes?, primary, secondary}`)
5. `creative_recommendations_json` (JSON array of `{ad_variant_id, element, proposed_change, reference?, reason?, source_id?}`)
6. `comparisons_json` (JSON array of analyzed or proposed A/B comparison objects)
7. `evidence_refs_json` (JSON array of `{source_id, detail}`)
8. `rationale` (plain text summary)

## 2. SQLite Databases (`dataset/*.sqlite`)

### `case_scopes.sqlite` -> table `case_scopes` (1,239 rows)
- `scope_id` (TEXT, PK), `case_id` (TEXT, nullable; `NULL` indicates peer/archive scope), `country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`, `eligible` (`1`, `0`, or `NULL`), `max_spend_usd` (REAL, nullable; `0.0` means closed/zero room, `NULL` means no scope-level cap specified).

### `ads.sqlite` -> table `ads` (221 rows)
- `ad_id` (TEXT, PK), `campaign_id` (TEXT), `ad_copy` (TEXT), `cta` (TEXT, nullable), `media_path` (TEXT, nullable; relative to `dataset/`, may contain `\n`-separated paths for carousels), `ad_source` (`'campaign'` or `'peer'`), `brand` (TEXT).

### `delivery_report.sqlite` -> table `delivery_report` (2,155 rows)
- `delivery_id` (TEXT, PK), `scope_id` (TEXT, FK -> `case_scopes.scope_id`), `delivery_date` (DATE), `impressions` (INT), `clicks` (INT), `interactions` (INT), `video_starts` (INT, nullable), `spend_usd` (REAL), `ad_id` (TEXT, FK -> `ads.ad_id`).

### `outcome_reports.sqlite` -> table `outcome_reports` (4,571 rows)
- `report_id` (TEXT, PK), `delivery_id` (TEXT, FK), `event` (TEXT), `stage` (`'funnel'` or `'outcome'`), `count` (INT, nullable; `NULL` = pending/unsettled), `reported_on` (DATE), `settles_on` (DATE, nullable), `measurement_definition` (TEXT, nullable).
- Authoritative precedence at `reported_on <= as_of`: Signed/Final reconciled reports supersede provisional/cumulative snapshots, while `"Dashboard placeholder"` and `"Operational dashboard export"` are non-authoritative when signed reconciliations exist.

### `secondary_reports.sqlite` -> table `secondary_reports` (2,193 rows)
- `report_id` (TEXT, PK), `delivery_id` (TEXT, FK), `metric` (TEXT), `numerator` (INT, nullable; `NULL` = pending), `denominator` (INT), `window_days` (INT), `reported_on` (DATE), `settles_on` (DATE, nullable).
- Rate is `(numerator / denominator) * 100.0`. Filter by `reported_on <= as_of` and `metric == request.secondary_metric`, selecting the latest `reported_on`.

### `ad_limits.sqlite` -> table `ad_limits` (792 rows)
- `limit_id` (TEXT, PK), `scope_id` (TEXT), `ad_id` (TEXT), `max_spend_usd` (REAL), `remaining_capacity` (INT, nullable), `effective_on` (DATE), `reported_on` (DATE), `reason` (TEXT).
- Filter by `reported_on <= as_of` and `effective_on <= as_of`; latest `(effective_on, reported_on, limit_id)` supersedes earlier provisional quotes. May carry signed creative-placement specs, reservation finance terms, or test-slot cost/capacity/timing quotes.

### `ab_tests.sqlite` -> table `ab_tests` (210 rows, 98 comparisons)
- `comparison_id` (TEXT), `arm_id` (TEXT), `delivery_id` (TEXT, FK), `assignment_method` (TEXT), `changed_element` (TEXT), `held_fixed` (TEXT), `reported_on` (DATE).
- Arms may span multiple deliveries; pooling is valid only when assignment/eligibility/deduplication rules support combining them.

### `video_segment_metrics.sqlite` -> table `video_segment_metrics` (594 rows)
- `segment_report_id` (TEXT, PK), `delivery_id` (TEXT, FK), `segment_start_ms` (INT), `segment_end_ms` (INT), `playbacks_at_start` (INT), `playbacks_at_end` (INT), `cta_clicks` (INT), `reported_on` (DATE).
- Timestamps are measured from the start of the linked video file.

## 3. Entity Relationship Summary
- `marketing_requests.campaign_id` -> `campaign_briefs/*.md` & `ads.campaign_id`
- `marketing_requests.case_id` -> `case_scopes.case_id` (1-to-many)
- `case_scopes.scope_id` -> `delivery_report.scope_id` (1-to-many) & `ad_limits.scope_id`
- `ads.ad_id` -> `delivery_report.ad_id` & `ad_limits.ad_id`
- `delivery_report.delivery_id` -> `outcome_reports.delivery_id`, `secondary_reports.delivery_id`, `ab_tests.delivery_id`, `video_segment_metrics.delivery_id`

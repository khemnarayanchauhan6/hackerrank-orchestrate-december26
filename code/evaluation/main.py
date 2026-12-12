"""Standalone evaluation CLI for evaluating generated output.csv against challenge rules."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.data_loader import DatasetRepository
from agent.llm_provider import LLMProvider, UsageTracker
from agent.schemas import AgentPlanOutput
from evaluation.evaluator import AgentEvaluator, write_evaluation_reports


def load_plans_from_csv(csv_path: Path) -> list[AgentPlanOutput]:
    plans: list[AgentPlanOutput] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            plans.append(
                AgentPlanOutput(
                    case_id=row["case_id"],
                    allocations_json=json.loads(row["allocations_json"]),
                    unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                    decision_metrics_json=json.loads(row["decision_metrics_json"]),
                    creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                    comparisons_json=json.loads(row["comparisons_json"]),
                    evidence_refs_json=json.loads(row["evidence_refs_json"]),
                    rationale=row["rationale"],
                )
            )
    return plans


def main() -> int:
    config = AgentConfig()
    repo = DatasetRepository(config)
    tracker = UsageTracker(total_requests_processed=len(repo.requests))
    llm = LLMProvider(config, tracker)
    evaluator = AgentEvaluator(repo, config, llm)
    plans = load_plans_from_csv(config.output_csv_path)
    results = evaluator.evaluate_all(plans)
    eval_md, eval_json, usage_md = write_evaluation_reports(results, tracker, config.evaluation_dir)
    passed = sum(1 for r in results if r.passed)
    print(f"Evaluated {len(results)} plans: {passed} passed, {len(results) - passed} failed.")
    print(f"Wrote {eval_md}, {eval_json}, {usage_md}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

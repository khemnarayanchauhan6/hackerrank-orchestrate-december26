"""Single-command entry point for the AI Marketing Budget Optimization Agent."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.agent import MarketingBudgetAgent
from evaluation.evaluator import AgentEvaluator, write_evaluation_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AI Marketing Budget Optimization Agent.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of requests to run.")
    parser.add_argument("--sample", action="store_true", help="Run against dataset/sample_marketing_requests.csv.")
    parser.add_argument(
        "--provider",
        choices=["auto", "openai", "gemini", "fallback"],
        default=None,
        help="Override LLM provider mode.",
    )
    parser.add_argument("--output", type=str, default=None, help="Override output CSV path.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation report generation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()

    config = AgentConfig()
    if args.provider:
        config.provider = args.provider

    agent = MarketingBudgetAgent(config)
    out_path = Path(args.output) if args.output else (
        config.code_dir / "logs" / "sample_output_pred.csv" if args.sample else config.output_csv_path
    )

    print(f"Dataset loaded: {len(agent.repo.requests)} scored requests, {len(agent.repo.sample_requests)} sample requests, {len(agent.repo.briefs_by_campaign)} campaign briefs.")
    print(f"Provider mode: {agent.llm.mode} (model={agent.llm.model})")
    if agent.repo.data_warnings:
        print(f"Data quality warnings detected during load: {len(agent.repo.data_warnings)} (logged)")

    plans, _traces, failures = agent.run_all(
        limit=args.limit,
        use_sample_requests=args.sample,
        output_path=out_path,
    )

    eval_passed = 0
    eval_failed = 0
    eval_md = eval_json = usage_md = None
    if not args.skip_eval:
        evaluator = AgentEvaluator(agent.repo, config, agent.llm)
        eval_results = evaluator.evaluate_all(plans)
        eval_passed = sum(1 for r in eval_results if r.passed)
        eval_failed = len(eval_results) - eval_passed
        if not args.sample:
            eval_md, eval_json, usage_md = write_evaluation_reports(
                eval_results, agent.tracker, config.evaluation_dir
            )

    elapsed = time.perf_counter() - t0
    usage = agent.tracker.summary()

    print("\n=== Execution Summary ===")
    print(f"Processed requests : {len(plans)}")
    print(f"Failed requests    : {len(failures)}")
    if failures:
        for cid, err in failures[:10]:
            print(f"  FAIL {cid}: {err}")
    print(f"Output CSV         : {out_path}")
    if not args.skip_eval:
        print(f"Evaluation         : {eval_passed}/{len(plans)} passed, {eval_failed} failed")
        if eval_md:
            print(f"Evaluation MD      : {eval_md}")
            print(f"Evaluation JSON    : {eval_json}")
            print(f"Usage Report MD    : {usage_md}")
    print(
        f"Model usage        : calls={usage['total_calls']}, total_tokens={usage['total_tokens']}, "
        f"est_cost=${usage['estimated_total_cost_usd']:.6f}"
    )
    print(f"Elapsed time       : {elapsed:.2f}s")

    return 0 if (not failures and eval_failed == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

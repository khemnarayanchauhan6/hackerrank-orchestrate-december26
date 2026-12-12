"""Top-level Marketing Budget Optimization Agent orchestrator."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Optional

from config import AgentConfig
from agent.data_loader import DatasetRepository
from agent.decision_engine import run_case_reasoning
from agent.llm_provider import LLMProvider, UsageTracker
from agent.schemas import AgentPlanOutput


OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class MarketingBudgetAgent:
    """Runs end-to-end marketing budget optimization across requests and writes traces & CSV."""

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.repo = DatasetRepository(self.config)
        self.tracker = UsageTracker()
        self.llm = LLMProvider(self.config, self.tracker)
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        self.config.logs_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("marketing_budget_agent")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            fh = logging.FileHandler(self.config.logs_dir / "agent_run.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(fh)
        return logger

    def process_case(self, case_id: str, save_trace: bool = True) -> tuple[AgentPlanOutput, dict]:
        plan, trace = run_case_reasoning(self.repo, self.config, self.llm, case_id)
        if save_trace:
            self.config.traces_dir.mkdir(parents=True, exist_ok=True)
            trace_payload = {"trace": trace, "plan": plan.model_dump()}
            (self.config.traces_dir / f"{case_id}.json").write_text(
                json.dumps(trace_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return plan, trace

    def run_all(
        self,
        limit: Optional[int] = None,
        use_sample_requests: bool = False,
        output_path: Optional[Path] = None,
    ) -> tuple[list[AgentPlanOutput], list[dict], list[tuple[str, str]]]:
        requests = self.repo.sample_requests if use_sample_requests else self.repo.requests
        if limit is not None:
            requests = requests[:limit]

        plans: list[AgentPlanOutput] = []
        traces: list[dict] = []
        failures: list[tuple[str, str]] = []

        for req in requests:
            try:
                plan, trace = self.process_case(req.case_id, save_trace=not use_sample_requests)
                plans.append(plan)
                traces.append(trace)
                self.tracker.total_requests_processed += 1
            except Exception as exc:
                self.logger.exception("Failed processing %s", req.case_id)
                failures.append((req.case_id, str(exc)))

        out_csv = output_path or self.config.output_csv_path
        self.write_output_csv(plans, out_csv)
        return plans, traces, failures

    @staticmethod
    def write_output_csv(plans: list[AgentPlanOutput], out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=OUTPUT_CSV_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            for p in plans:
                writer.writerow(p.to_csv_row())

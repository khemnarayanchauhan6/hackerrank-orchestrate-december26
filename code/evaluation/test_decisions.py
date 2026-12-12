"""Tests for agent tool calling, decision quality, and test feasibility calculations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.agent import MarketingBudgetAgent
from agent.tools import OPENAI_TOOL_SCHEMAS, ToolExecutor


@pytest.fixture(scope="module")
def agent() -> MarketingBudgetAgent:
    return MarketingBudgetAgent(AgentConfig(provider="fallback"))


def test_tool_registry_executes_all_four_tools(agent: MarketingBudgetAgent) -> None:
    assert len(OPENAI_TOOL_SCHEMAS) == 4
    ex = ToolExecutor(agent.repo, agent.config, agent.llm)
    for name, args in [
        ("retrieve_client_brief", {"case_id": "case_01"}),
        ("retrieve_campaign_performance", {"case_id": "case_01"}),
        ("inspect_creative", {"ad_id": "ad_13", "delivery_id": "delivery_03", "as_of": "2026-06-05"}),
        ("analyze_ab_comparisons", {"case_id": "case_01", "unallocated_budget_usd": 15}),
    ]:
        res = ex.execute(name, json.dumps(args))
        assert "error" not in res


def test_sample_37_cases_match_worked_allocations(agent: MarketingBudgetAgent) -> None:
    import csv

    with agent.config.sample_output_csv.open(newline="", encoding="utf-8") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}

    for req in agent.repo.sample_requests:
        plan, _trace = agent.process_case(req.case_id, save_trace=False)
        g = gold[req.case_id]
        g_alloc = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(g["allocations_json"])
        )
        p_alloc = sorted(
            (a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd))
            for a in plan.allocations_json
        )
        assert p_alloc == g_alloc, f"{req.case_id}: got {p_alloc}, expected {g_alloc}"
        assert abs(float(plan.unallocated_budget_usd) - float(g["unallocated_budget_usd"])) < 1e-6


def test_proposed_test_cost_and_deadline_feasibility(agent: MarketingBudgetAgent) -> None:
    plan, _ = agent.process_case("case_50", save_trace=False)
    proposed = [c for c in plan.comparisons_json if c.status == "proposed"]
    assert len(proposed) >= 1
    assert proposed[0].estimated_cost_usd == 50.0  # 2 * $22 + $6 setup
    assert proposed[0].fits_deadline is True

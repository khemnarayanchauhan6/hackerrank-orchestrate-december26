"""Tests for budget caps, ad limits, eligibility, and protected secondary metric constraints."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.budget_optimizer import verify_and_enforce_constraints
from agent.client_retrieval import retrieve_client_brief
from agent.data_loader import DatasetRepository
from agent.performance_analyzer import retrieve_campaign_performance
from agent.schemas import AllocationItem, ScopeRef


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository(AgentConfig())


def test_verifier_rejects_negative_and_ineligible_and_over_cap(repo: DatasetRepository) -> None:
    req = repo.get_request("case_01")
    brief = retrieve_client_brief(repo, "case_01")
    perf = retrieve_campaign_performance(repo, "case_01")

    # Propose: ad_13 in scope_110 (fails 10% uninstall limit at 12%), and ad_12 over $55 ad_limit
    bad_proposals = [
        AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=50),
        AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_110"), allocation_usd=99),
        AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_29"), allocation_usd=500),
    ]
    verified, unalloc, violations = verify_and_enforce_constraints(
        req, brief, perf["eligible_deliveries"], {}, bad_proposals
    )
    assert len(violations) >= 3
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in verified}
    assert ("ad_13", "scope_110") not in alloc_map
    assert alloc_map[("ad_12", "scope_110")] == 55
    assert alloc_map[("ad_13", "scope_29")] == 110
    assert unalloc == 15


def test_operator_gte_secondary_constraint_enforced(repo: DatasetRepository) -> None:
    # case_11 has operator '>=' 92% delivery success rate
    req = repo.get_request("case_11")
    brief = retrieve_client_brief(repo, "case_11")
    perf = retrieve_campaign_performance(repo, "case_11")
    # ad_48 in scope_17 had 80% < 92%, so must be rejected
    bad = [AllocationItem(ad_variant_id="ad_48", scope=ScopeRef(scope_id="scope_17"), allocation_usd=50)]
    verified, unalloc, violations = verify_and_enforce_constraints(
        req, brief, perf["eligible_deliveries"], {}, bad
    )
    assert verified == []
    assert unalloc == req.budget_usd
    assert len(violations) >= 1

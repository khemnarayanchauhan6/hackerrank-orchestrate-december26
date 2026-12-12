"""Tests for data loading, error handling, client retrieval, and cutoff filtering."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.client_retrieval import retrieve_client_brief
from agent.data_loader import DataQualityError, DatasetRepository


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository(AgentConfig())


def test_loads_all_500_scored_and_37_sample_requests(repo: DatasetRepository) -> None:
    assert len(repo.requests) == 500
    assert len(repo.sample_requests) == 37
    assert len(repo.briefs_by_campaign) == 30
    assert len(repo.ads_by_id) == 221


def test_missing_dataset_dir_raises_data_quality_error(tmp_path: Path) -> None:
    cfg = AgentConfig(dataset_dir=tmp_path / "nonexistent", requests_csv=tmp_path / "missing.csv")
    with pytest.raises(DataQualityError):
        DatasetRepository(cfg)


def test_cutoff_excludes_future_ad_limits(repo: DatasetRepository) -> None:
    # case_50 has as_of=2026-01-27; ad-limit_11 is effective/reported 2026-01-28
    brief = retrieve_client_brief(repo, "case_50")
    active_ids = {l["limit_id"] for l in brief["active_ad_limits"]}
    excluded_ids = {l["limit_id"] for l in brief["excluded_ad_limits_after_cutoff"]}
    assert "ad-limit_10" in active_ids
    assert "ad-limit_11" in excluded_ids


def test_client_brief_constraints_retrieved(repo: DatasetRepository) -> None:
    brief = retrieve_client_brief(repo, "case_01")
    assert brief["campaign_id"] == "campaign_03"
    assert brief["budget_usd"] == 180.0
    assert brief["objective"] == "cost_per_outcome"
    assert brief["secondary_metric"]["name"] == "seven_day_uninstall_rate"
    assert brief["secondary_metric"]["operator"] == "<="
    assert brief["secondary_metric"]["limit_pct"] == 10.0
    assert len(brief["eligible_scopes"]) >= 1

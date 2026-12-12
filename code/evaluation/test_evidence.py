"""Tests for performance calculations, authoritative reports, A/B comparisons, and creative mapping."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from config import AgentConfig
from agent.comparison_engine import analyze_ab_comparisons
from agent.creative_analyzer import inspect_creative
from agent.data_loader import DatasetRepository
from agent.performance_analyzer import retrieve_campaign_performance, safe_div


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository(AgentConfig())


def test_safe_div_avoids_zero_division() -> None:
    assert safe_div(10, 0) is None
    assert safe_div(None, 5) is None
    assert safe_div(10, 4) == 2.5


def test_delayed_and_pending_reporting_respected(repo: DatasetRepository) -> None:
    # case_01 as_of=2026-06-05: delivery_04 secondary report is pending
    perf = retrieve_campaign_performance(repo, "case_01")
    d4 = next(d for d in perf["eligible_deliveries"] if d["delivery_id"] == "delivery_04")
    assert d4["secondary"]["status"] == "pending"
    assert d4["secondary"]["value"] is None
    assert d4["secondary"]["meets_limit"] is None


def test_authoritative_outcome_supersedes_operational_export(repo: DatasetRepository) -> None:
    # case_323 delivery_1061 has signed review count=13 (2026-01-28) vs operational dashboard export=27 (2026-01-29)
    perf = retrieve_campaign_performance(repo, "case_323")
    d = next(x for x in perf["eligible_deliveries"] if x["delivery_id"] == "delivery_1061")
    assert d["qualifying_outcomes"] == 13
    assert d["outcome_report_id"] == "outcome-report_2200"


def test_funnel_clicks_not_equated_to_outcomes(repo: DatasetRepository) -> None:
    # case_46 delivery_1963 only has outbound_click (funnel), not qualifying outcome
    perf = retrieve_campaign_performance(repo, "case_46")
    all_other = perf["ineligible_deliveries"] + perf["referenced_deliveries"]
    d = next(x for x in all_other if x["delivery_id"] == "delivery_1963")
    assert d["qualifying_outcomes"] is None
    assert d["primary"]["status"] == "unavailable"
    assert d["funnel_metrics"]["ctr_pct"] is not None


def test_ab_comparison_detects_non_poolable_deliveries(repo: DatasetRepository) -> None:
    comp = analyze_ab_comparisons(repo, "case_52")
    analyzed = comp["analyzed_comparisons"]
    assert any(c["comparison_id"] == "ab-test_52" for c in analyzed)
    ab52 = next(c for c in analyzed if c["comparison_id"] == "ab-test_52")
    assert len(ab52["pooling_notes"]) >= 1


def test_creative_inspection_handles_carousel_and_video_segments(repo: DatasetRepository) -> None:
    cfg = AgentConfig()
    # Carousel ad_33
    cre_car = inspect_creative(repo, cfg, None, ad_id="ad_33")
    assert cre_car["media_inspection"]["media_type"] == "carousel"
    assert len(cre_car["media_inspection"]["images"]) == 8

    # Video segment inspection on case_34 delivery_520 (ad_13)
    cre_vid = inspect_creative(repo, cfg, None, ad_id="ad_13", delivery_id="delivery_520", as_of="2026-06-15")
    assert cre_vid["media_inspection"]["media_type"] == "video"
    assert len(cre_vid["video_segments"]) >= 2
    assert cre_vid["video_segments"][1]["cta_clicks_per_100_starts"] > cre_vid["video_segments"][0]["cta_clicks_per_100_starts"]

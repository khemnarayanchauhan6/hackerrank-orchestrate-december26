"""Data discovery, validation, duplicate detection, and indexed loading for challenge datasets."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from config import AgentConfig
from agent.schemas import (
    ABTestRow,
    AdLimitRecord,
    AdRecord,
    CampaignBrief,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    ScopeRecord,
    SecondaryReportRecord,
    VideoSegmentRecord,
)


class DataQualityError(RuntimeError):
    """Raised when required challenge files or schema columns are missing."""


REQUIRED_REQUEST_COLUMNS = {
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
}

REQUIRED_SQLITE_TABLES: dict[str, set[str]] = {
    "ads.sqlite": {"ads": {"ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"}},
    "case_scopes.sqlite": {
        "case_scopes": {
            "scope_id", "case_id", "country", "region", "audience",
            "platform", "channel", "device", "os", "language", "age_band",
            "eligible", "max_spend_usd",
        }
    },
    "delivery_report.sqlite": {
        "delivery_report": {
            "delivery_id", "scope_id", "delivery_date", "impressions",
            "clicks", "interactions", "video_starts", "spend_usd", "ad_id",
        }
    },
    "outcome_reports.sqlite": {
        "outcome_reports": {
            "report_id", "delivery_id", "event", "stage", "count",
            "reported_on", "settles_on", "measurement_definition",
        }
    },
    "secondary_reports.sqlite": {
        "secondary_reports": {
            "report_id", "delivery_id", "metric", "numerator",
            "denominator", "window_days", "reported_on", "settles_on",
        }
    },
    "ad_limits.sqlite": {
        "ad_limits": {
            "limit_id", "scope_id", "ad_id", "max_spend_usd",
            "remaining_capacity", "effective_on", "reported_on", "reason",
        }
    },
    "ab_tests.sqlite": {
        "ab_tests": {
            "comparison_id", "arm_id", "delivery_id", "assignment_method",
            "changed_element", "held_fixed", "reported_on",
        }
    },
    "video_segment_metrics.sqlite": {
        "video_segment_metrics": {
            "segment_report_id", "delivery_id", "segment_start_ms",
            "segment_end_ms", "playbacks_at_start", "playbacks_at_end",
            "cta_clicks", "reported_on",
        }
    },
}


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _parse_campaign_brief(md_path: Path) -> CampaignBrief:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else md_path.stem
    cid_match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
    campaign_id = cid_match.group(1).strip() if cid_match else ""

    def extract_section(header: str) -> str:
        pat = re.compile(rf"##\s+{re.escape(header)}\s*\n(.*?)(?=\n##\s+|\Z)", re.DOTALL)
        m = pat.search(text)
        return m.group(1).strip() if m else ""

    about = extract_section("What the campaign is about")
    success = extract_section("Success criteria")
    budget_sec = extract_section("Budget")

    pm_match = re.search(r"\*\*Primary metric\*\*\s*(.+)", success)
    qo_match = re.search(r"\*\*Qualifying outcome\*\*\s*(.+)", success)
    tot_match = re.search(r"\*\*Total budget\*\*\s*USD\s*([\d,.]+)", budget_sec)
    test_match = re.search(r"\*\*Testing allowance\*\*.*?USD\s*([\d,.]+)", budget_sec)
    dl_match = re.search(r"\*\*Decision deadline\*\*\s*(.+)", budget_sec)

    return CampaignBrief(
        campaign_id=campaign_id,
        file_name=md_path.name,
        title=title,
        about=about,
        primary_metric_text=pm_match.group(1).strip() if pm_match else "",
        qualifying_outcome_text=qo_match.group(1).strip() if qo_match else "",
        total_budget_usd=float(tot_match.group(1).replace(",", "")) if tot_match else None,
        testing_allowance_usd=float(test_match.group(1).replace(",", "")) if test_match else None,
        decision_deadline_text=dl_match.group(1).strip() if dl_match else "",
        raw_markdown=text,
    )


class DatasetRepository:
    """In-memory indexed store over all challenge CSV, Markdown, SQLite, and media files."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.dataset_dir = config.dataset_dir
        self.data_warnings: list[str] = []

        self.requests: list[MarketingRequest] = []
        self.requests_by_id: dict[str, MarketingRequest] = {}
        self.sample_requests: list[MarketingRequest] = []
        self.sample_requests_by_id: dict[str, MarketingRequest] = {}

        self.briefs_by_campaign: dict[str, CampaignBrief] = {}
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = defaultdict(list)

        self.scope_by_id: dict[str, ScopeRecord] = {}
        self.scopes_by_case: dict[str, list[ScopeRecord]] = defaultdict(list)
        self.peer_scopes: list[ScopeRecord] = []

        self.delivery_by_id: dict[str, DeliveryRecord] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[DeliveryRecord]] = defaultdict(list)

        self.outcomes_by_delivery: dict[str, list[OutcomeReportRecord]] = defaultdict(list)
        self.secondary_by_delivery: dict[str, list[SecondaryReportRecord]] = defaultdict(list)
        self.ad_limits_by_scope_ad: dict[tuple[str, str], list[AdLimitRecord]] = defaultdict(list)
        self.ad_limits_by_scope: dict[str, list[AdLimitRecord]] = defaultdict(list)

        self.ab_tests_by_comp: dict[str, list[ABTestRow]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[ABTestRow]] = defaultdict(list)
        self.video_segments_by_delivery: dict[str, list[VideoSegmentRecord]] = defaultdict(list)
        self.missing_media_ads: dict[str, list[str]] = {}

        self._load_all()

    def _query_sqlite(self, db_name: str, table_name: str) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / db_name
        if not db_path.exists():
            raise DataQualityError(f"Missing required SQLite database: {db_path}")
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if table_name not in tables:
                raise DataQualityError(f"Missing table '{table_name}' in {db_path}")
            cols = {r[1] for r in con.execute(f"PRAGMA table_info({table_name})").fetchall()}
            expected_cols = REQUIRED_SQLITE_TABLES[db_name][table_name]
            missing_cols = expected_cols - cols
            if missing_cols:
                raise DataQualityError(f"Missing columns {sorted(missing_cols)} in {db_name}:{table_name}")
            return [dict(row) for row in con.execute(f"SELECT * FROM {table_name}").fetchall()]
        finally:
            con.close()

    def _load_requests_csv(self, path: Path, required: bool = True) -> list[MarketingRequest]:
        if not path.exists():
            if required:
                raise DataQualityError(f"Missing required requests CSV: {path}")
            return []
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise DataQualityError(f"Empty CSV header in {path}")
            missing_cols = REQUIRED_REQUEST_COLUMNS - set(reader.fieldnames)
            if missing_cols:
                raise DataQualityError(f"Missing columns {sorted(missing_cols)} in {path}")
            seen_ids: set[str] = set()
            items: list[MarketingRequest] = []
            for idx, row in enumerate(reader, start=2):
                cid = (row.get("case_id") or "").strip()
                if not cid:
                    self.data_warnings.append(f"{path.name} line {idx}: empty case_id skipped")
                    continue
                if cid in seen_ids:
                    self.data_warnings.append(f"{path.name}: duplicate case_id '{cid}' detected")
                    continue
                seen_ids.add(cid)
                items.append(
                    MarketingRequest(
                        case_id=cid,
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=row["as_of"].strip(),
                        decision_deadline=row["decision_deadline"].strip(),
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"].strip(),  # type: ignore[arg-type]
                        success_event=row["success_event"].strip(),
                        outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=row["secondary_operator"].strip(),  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
                )
        return items

    def _load_all(self) -> None:
        if not self.dataset_dir.exists():
            raise DataQualityError(f"Dataset directory not found: {self.dataset_dir}")

        self.requests = self._load_requests_csv(self.config.requests_csv, required=True)
        self.requests_by_id = {r.case_id: r for r in self.requests}

        self.sample_requests = self._load_requests_csv(self.config.sample_requests_csv, required=False)
        self.sample_requests_by_id = {r.case_id: r for r in self.sample_requests}

        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            raise DataQualityError(f"Missing campaign_briefs directory: {briefs_dir}")
        for md_path in sorted(briefs_dir.glob("*.md")):
            brief = _parse_campaign_brief(md_path)
            if brief.campaign_id:
                self.briefs_by_campaign[brief.campaign_id] = brief

        for row in self._query_sqlite("ads.sqlite", "ads"):
            ad = AdRecord(**row)
            if ad.ad_id in self.ads_by_id:
                self.data_warnings.append(f"Duplicate ad_id '{ad.ad_id}' in ads.sqlite")
                continue
            self.ads_by_id[ad.ad_id] = ad
            self.ads_by_campaign[ad.campaign_id].append(ad)
            missing = [p for p in ad.media_paths() if not (self.dataset_dir / p).exists()]
            if missing:
                self.missing_media_ads[ad.ad_id] = missing
                self.data_warnings.append(f"Missing media for {ad.ad_id}: {missing}")

        for row in self._query_sqlite("case_scopes.sqlite", "case_scopes"):
            sc = ScopeRecord(**row)
            if sc.scope_id in self.scope_by_id:
                self.data_warnings.append(f"Duplicate scope_id '{sc.scope_id}' in case_scopes.sqlite")
                continue
            self.scope_by_id[sc.scope_id] = sc
            if sc.case_id:
                self.scopes_by_case[sc.case_id].append(sc)
            else:
                self.peer_scopes.append(sc)

        for row in self._query_sqlite("delivery_report.sqlite", "delivery_report"):
            dr = DeliveryRecord(**row)
            if dr.delivery_id in self.delivery_by_id:
                self.data_warnings.append(f"Duplicate delivery_id '{dr.delivery_id}' in delivery_report.sqlite")
                continue
            self.delivery_by_id[dr.delivery_id] = dr
            self.deliveries_by_scope[dr.scope_id].append(dr)
            self.deliveries_by_ad[dr.ad_id].append(dr)

        seen_reports: set[str] = set()
        for row in self._query_sqlite("outcome_reports.sqlite", "outcome_reports"):
            rec = OutcomeReportRecord(**row)
            if rec.report_id in seen_reports:
                self.data_warnings.append(f"Duplicate outcome report_id '{rec.report_id}'")
                continue
            seen_reports.add(rec.report_id)
            self.outcomes_by_delivery[rec.delivery_id].append(rec)

        seen_sec: set[str] = set()
        for row in self._query_sqlite("secondary_reports.sqlite", "secondary_reports"):
            rec = SecondaryReportRecord(**row)
            if rec.report_id in seen_sec:
                self.data_warnings.append(f"Duplicate secondary report_id '{rec.report_id}'")
                continue
            seen_sec.add(rec.report_id)
            self.secondary_by_delivery[rec.delivery_id].append(rec)

        seen_lim: set[str] = set()
        for row in self._query_sqlite("ad_limits.sqlite", "ad_limits"):
            rec = AdLimitRecord(**row)
            if rec.limit_id in seen_lim:
                self.data_warnings.append(f"Duplicate limit_id '{rec.limit_id}'")
                continue
            seen_lim.add(rec.limit_id)
            self.ad_limits_by_scope_ad[(rec.scope_id, rec.ad_id)].append(rec)
            self.ad_limits_by_scope[rec.scope_id].append(rec)

        seen_ab: set[tuple[str, str, str]] = set()
        for row in self._query_sqlite("ab_tests.sqlite", "ab_tests"):
            rec = ABTestRow(**row)
            key = (rec.comparison_id, rec.arm_id, rec.delivery_id)
            if key in seen_ab:
                self.data_warnings.append(f"Duplicate ab_tests row {key}")
                continue
            seen_ab.add(key)
            self.ab_tests_by_comp[rec.comparison_id].append(rec)
            self.ab_tests_by_delivery[rec.delivery_id].append(rec)

        seen_seg: set[str] = set()
        for row in self._query_sqlite("video_segment_metrics.sqlite", "video_segment_metrics"):
            rec = VideoSegmentRecord(**row)
            if rec.segment_report_id in seen_seg:
                self.data_warnings.append(f"Duplicate segment_report_id '{rec.segment_report_id}'")
                continue
            seen_seg.add(rec.segment_report_id)
            self.video_segments_by_delivery[rec.delivery_id].append(rec)

    def get_request(self, case_id: str) -> MarketingRequest:
        if case_id in self.requests_by_id:
            return self.requests_by_id[case_id]
        if case_id in self.sample_requests_by_id:
            return self.sample_requests_by_id[case_id]
        raise KeyError(f"Unknown case_id: {case_id}")

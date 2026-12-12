"""Pydantic schemas for challenge inputs, tool outputs, agent decisions, and output.csv."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    campaign_id: str
    file_name: str
    title: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: Optional[float] = None
    testing_allowance_usd: Optional[float] = None
    decision_deadline_text: str = ""
    raw_markdown: str = ""


class ScopeRecord(BaseModel):
    scope_id: str
    case_id: Optional[str] = None
    country: Optional[str] = None
    region: Optional[str] = None
    audience: Optional[str] = None
    platform: Optional[str] = None
    channel: Optional[str] = None
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[int] = None
    max_spend_usd: Optional[float] = None


class AdRecord(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: str = ""
    cta: Optional[str] = None
    media_path: Optional[str] = None
    ad_source: str
    brand: str

    @field_validator("ad_copy", mode="before")
    @classmethod
    def coerce_ad_copy(cls, v: Any) -> str:
        return "" if v is None else str(v)

    def media_paths(self) -> list[str]:
        if not self.media_path:
            return []
        return [p.strip() for p in self.media_path.splitlines() if p.strip()]


class DeliveryRecord(BaseModel):
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: Optional[int] = None
    clicks: Optional[int] = None
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: float
    ad_id: str


class OutcomeReportRecord(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: Optional[int] = None
    reported_on: str
    settles_on: Optional[str] = None
    measurement_definition: Optional[str] = None


class SecondaryReportRecord(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: int
    window_days: int
    reported_on: str
    settles_on: Optional[str] = None


class AdLimitRecord(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float
    remaining_capacity: Optional[int] = None
    effective_on: str
    reported_on: str
    reason: str


class ABTestRow(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentRecord(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: str


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float

    @field_validator("allocation_usd")
    @classmethod
    def check_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("allocation_usd cannot be negative")
        return round(float(v), 2)


class PrimaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str = "percent"
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendation(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


def _clean_number(val: float) -> int | float:
    rounded = round(float(val), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


class AgentPlanOutput(BaseModel):
    """Exact output contract for one row of output.csv."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRef] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize into the exact 8-column compact JSON CSV row."""
        def dump_list(items: list[BaseModel]) -> str:
            payload = [item.model_dump(exclude_none=True) for item in items]
            # Keep comparison_id=None and ad_variant_id=None or value=None where explicitly part of contract
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        # Preserve explicit null fields required by output_json.md
        alloc_payload = [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope": {"scope_id": a.scope.scope_id},
                "allocation_usd": _clean_number(a.allocation_usd),
            }
            for a in self.allocations_json
        ]
        dm_payload = []
        for d in self.decision_metrics_json:
            p = {
                "name": d.primary.name,
                "unit": d.primary.unit,
                "value": _clean_number(d.primary.value) if d.primary.value is not None else None,
                "status": d.primary.status,
            }
            s: dict[str, Any] = {
                "name": d.secondary.name,
                "unit": d.secondary.unit,
                "value": _clean_number(d.secondary.value) if d.secondary.value is not None else None,
                "status": d.secondary.status,
                "limit": _clean_number(d.secondary.limit),
                "operator": d.secondary.operator,
                "meets_limit": d.secondary.meets_limit,
            }
            if d.secondary.numerator is not None:
                s["numerator"] = d.secondary.numerator
            if d.secondary.denominator is not None:
                s["denominator"] = d.secondary.denominator
            obj: dict[str, Any] = {
                "ad_variant_id": d.ad_variant_id,
                "scope": {"scope_id": d.scope.scope_id},
            }
            if d.spend_usd is not None:
                obj["spend_usd"] = _clean_number(d.spend_usd)
            if d.qualifying_outcomes is not None:
                obj["qualifying_outcomes"] = int(d.qualifying_outcomes)
            obj["primary"] = p
            obj["secondary"] = s
            dm_payload.append(obj)

        cre_payload = []
        for c in self.creative_recommendations_json:
            cobj: dict[str, Any] = {
                "ad_variant_id": c.ad_variant_id,
                "element": c.element,
                "proposed_change": c.proposed_change,
            }
            if c.reference is not None:
                cobj["reference"] = c.reference
            if c.reason is not None:
                cobj["reason"] = c.reason
            if c.source_id is not None:
                cobj["source_id"] = c.source_id
            cre_payload.append(cobj)

        comp_payload = []
        for cm in self.comparisons_json:
            cmobj: dict[str, Any] = {
                "status": cm.status,
                "comparison_id": cm.comparison_id,
                "arms": cm.arms,
                "varied": cm.varied,
                "held_fixed": cm.held_fixed,
            }
            if cm.finding is not None:
                cmobj["finding"] = cm.finding
            if cm.decision_rule is not None:
                cmobj["decision_rule"] = cm.decision_rule
            if cm.estimated_cost_usd is not None:
                cmobj["estimated_cost_usd"] = _clean_number(cm.estimated_cost_usd)
            if cm.available_for_test_usd is not None:
                cmobj["available_for_test_usd"] = _clean_number(cm.available_for_test_usd)
            if cm.fits_budget is not None:
                cmobj["fits_budget"] = cm.fits_budget
            if cm.fits_deadline is not None:
                cmobj["fits_deadline"] = cm.fits_deadline
            comp_payload.append(cmobj)

        ev_payload = [{"source_id": e.source_id, "detail": e.detail} for e in self.evidence_refs_json]

        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(alloc_payload, ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": _clean_number(self.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(dm_payload, ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(cre_payload, ensure_ascii=False, separators=(",", ":")),
            "comparisons_json": json.dumps(comp_payload, ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(ev_payload, ensure_ascii=False, separators=(",", ":")),
            "rationale": " ".join(self.rationale.splitlines()).strip(),
        }


class LLMCallRecord(BaseModel):
    provider: str
    model: str
    purpose: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None

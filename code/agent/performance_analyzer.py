"""Tool B: Campaign & Delivery Performance Retrieval and Metric Computation."""

from __future__ import annotations

import math
from typing import Any, Optional

from agent.client_retrieval import retrieve_client_brief
from agent.data_loader import DatasetRepository
from agent.schemas import (
    DeliveryRecord,
    MarketingRequest,
    OutcomeReportRecord,
    ScopeRecord,
    SecondaryReportRecord,
)


def _outcome_authoritative_tier(rec: OutcomeReportRecord) -> int:
    """Rank outcome reports: signed/final reconciliations > standard > open review > dashboard placeholder."""
    md = (rec.measurement_definition or "").lower()
    if any(
        kw in md
        for kw in (
            "final unique qualifying outcomes",
            "final attributed outcome",
            "signed review replacing",
            "signed return reconciliation",
            "signed seven-day reconciliation",
            "reconciled unique qualifying",
        )
    ):
        return 3
    if any(
        kw in md
        for kw in (
            "dashboard placeholder",
            "operational dashboard export",
            "provisional",
        )
    ):
        return 0
    if "qualification review still open" in md or "migration reconciliation pending" in md:
        return 1
    return 2


def select_authoritative_outcome_report(
    reports: list[OutcomeReportRecord],
    as_of: str,
    success_event: str,
) -> tuple[Optional[OutcomeReportRecord], list[OutcomeReportRecord], list[str]]:
    """Select the authoritative stage='outcome' report visible by as_of."""
    warnings: list[str] = []
    visible = [r for r in reports if r.stage == "outcome" and r.reported_on <= as_of]
    excluded_after = [r for r in reports if r.stage == "outcome" and r.reported_on > as_of]
    if excluded_after:
        warnings.append(
            f"Excluded {len(excluded_after)} post-cutoff outcome report(s) after {as_of}."
        )
    if not visible:
        return None, [], warnings

    matching = [r for r in visible if r.event == success_event]
    pool = matching if matching else visible
    if not matching:
        warnings.append(
            f"Outcome event mismatch: expected '{success_event}', found {[r.event for r in visible]}."
        )

    # Do not let tier-0 dashboard placeholder/operational export override tier >= 2 signed/standard reports
    max_tier = max(_outcome_authoritative_tier(r) for r in pool)
    if max_tier >= 2:
        candidates = [r for r in pool if _outcome_authoritative_tier(r) >= 2]
        # Among >=2, prefer higher tier, then latest reported_on
        chosen = max(
            candidates,
            key=lambda r: (_outcome_authoritative_tier(r), r.reported_on, r.report_id),
        )
    else:
        chosen = max(
            pool,
            key=lambda r: (_outcome_authoritative_tier(r), r.reported_on, r.report_id),
        )

    if len(pool) > 1:
        superseded = [r.report_id for r in pool if r.report_id != chosen.report_id]
        warnings.append(
            f"Selected authoritative outcome report {chosen.report_id} (count={chosen.count}, "
            f"reported_on={chosen.reported_on}); superseded {superseded}."
        )
    return chosen, visible, warnings


def select_authoritative_secondary_report(
    reports: list[SecondaryReportRecord],
    as_of: str,
    metric_name: str,
) -> tuple[Optional[SecondaryReportRecord], list[str]]:
    """Select latest secondary report matching metric_name visible by as_of."""
    warnings: list[str] = []
    visible = [r for r in reports if r.reported_on <= as_of]
    excluded = [r for r in reports if r.reported_on > as_of]
    if excluded:
        warnings.append(
            f"Excluded {len(excluded)} post-cutoff secondary report(s) after {as_of}."
        )
    if not visible:
        return None, warnings

    matching = [r for r in visible if r.metric == metric_name]
    if not matching:
        warnings.append(
            f"No secondary report matching '{metric_name}'; available metrics={[r.metric for r in visible]}."
        )
        return None, warnings

    chosen = max(matching, key=lambda r: (r.reported_on, r.report_id))
    return chosen, warnings


def evaluate_secondary_operator(
    value_pct: Optional[float],
    operator: str,
    limit_pct: float,
) -> Optional[bool]:
    """Evaluate secondary metric limit safely; returns None when value is pending/unavailable."""
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def safe_div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0:
        return None
    return float(num) / float(den)


def analyze_delivery(
    repo: DatasetRepository,
    req: MarketingRequest,
    delivery: DeliveryRecord,
    scope: Optional[ScopeRecord],
    per_ad_contrib: dict[str, float],
    active_limit_map: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Compute funnel, primary, secondary, and quality metrics for a single delivery as of cutoff."""
    warnings: list[str] = []
    if delivery.delivery_date > req.as_of:
        warnings.append(f"Delivery {delivery.delivery_date} is after cutoff {req.as_of}.")

    out_reports = repo.outcomes_by_delivery.get(delivery.delivery_id, [])
    funnel_reports = [
        r.model_dump()
        for r in out_reports
        if r.stage == "funnel" and r.reported_on <= req.as_of
    ]
    for fr in funnel_reports:
        md = (fr.get("measurement_definition") or "").lower()
        if "incomplete" in md or "provisional" in md or "partial" in md:
            warnings.append(
                f"Funnel report {fr['report_id']} has incomplete/provisional data: {fr['measurement_definition']}"
            )

    auth_out, _, out_warns = select_authoritative_outcome_report(
        out_reports, req.as_of, req.success_event
    )
    warnings.extend(out_warns)

    sec_reports = repo.secondary_by_delivery.get(delivery.delivery_id, [])
    auth_sec, sec_warns = select_authoritative_secondary_report(
        sec_reports, req.as_of, req.secondary_metric
    )
    warnings.extend(sec_warns)

    # Funnel efficiency metrics (never equated with qualifying outcomes)
    impr = delivery.impressions
    clicks = delivery.clicks
    spend = delivery.spend_usd
    ctr_pct = round((clicks / impr) * 100.0, 4) if (clicks is not None and impr and impr > 0) else None
    cpc_usd = round(spend / clicks, 4) if (clicks and clicks > 0) else None
    cpm_usd = round((spend / impr) * 1000.0, 4) if (impr and impr > 0) else None

    # Qualifying outcome & primary metric
    q_count: Optional[int] = None
    out_status = "unavailable"
    if auth_out is not None:
        if auth_out.event != req.success_event:
            out_status = "unavailable"
            warnings.append(
                f"Delivery {delivery.delivery_id} only reports '{auth_out.event}', not '{req.success_event}'."
            )
        elif auth_out.count is None:
            out_status = "pending"
        else:
            q_count = int(auth_out.count)
            out_status = "confirmed"

    cvr_pct = (
        round((q_count / clicks) * 100.0, 4)
        if (q_count is not None and clicks and clicks > 0)
        else None
    )

    unit_value = per_ad_contrib.get(delivery.ad_id, req.outcome_value_usd)
    incentive = req.incentive_cost_usd or 0.0
    net_unit_value = (unit_value - incentive) if unit_value is not None else None

    primary_val: Optional[float] = None
    primary_unit = "USD"
    primary_status = out_status
    if req.objective == "cost_per_outcome":
        primary_unit = "USD"
        if out_status == "confirmed" and q_count is not None:
            if q_count > 0:
                primary_val = round(spend / q_count, 2)
            else:
                primary_val = None
                primary_status = "unavailable"
                warnings.append("Zero qualifying outcomes -> cost_per_outcome unavailable (avoid div by zero).")
    elif req.objective == "max_confirmed_outcomes":
        primary_unit = "count"
        if out_status == "confirmed" and q_count is not None:
            primary_val = float(q_count)
    elif req.objective == "net_value":
        primary_unit = "USD"
        if out_status == "confirmed" and q_count is not None:
            if net_unit_value is not None:
                primary_val = round(q_count * net_unit_value - spend, 2)
            else:
                primary_val = None
                primary_status = "unavailable"
                warnings.append("Missing outcome_value_usd / signed contribution for net_value calculation.")

    # Secondary metric
    sec_val: Optional[float] = None
    sec_status = "unavailable"
    sec_num: Optional[int] = None
    sec_den: Optional[int] = None
    meets_limit: Optional[bool] = None
    if auth_sec is not None:
        sec_den = auth_sec.denominator
        if auth_sec.numerator is None:
            sec_status = "pending"
            meets_limit = None
        elif auth_sec.denominator <= 0:
            sec_status = "unavailable"
            meets_limit = None
            warnings.append("Secondary denominator is zero -> unavailable.")
        else:
            sec_num = int(auth_sec.numerator)
            sec_val = round((sec_num / sec_den) * 100.0, 2)
            sec_status = "confirmed"
            meets_limit = evaluate_secondary_operator(
                sec_val, req.secondary_operator, req.secondary_limit_pct
            )
            if sec_den < repo.config.small_sample_threshold:
                warnings.append(f"Small secondary cohort size (n={sec_den} < {repo.config.small_sample_threshold}).")

    if q_count is not None and q_count < repo.config.small_sample_threshold:
        warnings.append(f"Small qualifying outcome count (n={q_count} < {repo.config.small_sample_threshold}).")

    # Projected reservation / block metrics if applicable
    lim_info = active_limit_map.get((delivery.scope_id, delivery.ad_id))
    projected_outcomes: Optional[int] = None
    projected_net_value: Optional[float] = None
    if lim_info and (lim_info.get("parsed_reservation_usd") is not None or req.objective in ("net_value", "max_confirmed_outcomes")):
        quoted_spend = lim_info.get("parsed_reservation_usd") or lim_info.get("max_spend_usd")
        if quoted_spend and spend > 0 and q_count is not None:
            projected_outcomes = int(math.floor((quoted_spend / spend) * q_count + 1e-9))
            if net_unit_value is not None:
                projected_net_value = round(projected_outcomes * net_unit_value - quoted_spend, 2)

    ad = repo.ads_by_id.get(delivery.ad_id)
    return {
        "delivery_id": delivery.delivery_id,
        "scope_id": delivery.scope_id,
        "ad_id": delivery.ad_id,
        "ad_source": ad.ad_source if ad else None,
        "brand": ad.brand if ad else None,
        "delivery_date": delivery.delivery_date,
        "scope": scope.model_dump() if scope else None,
        "impressions": impr,
        "clicks": clicks,
        "interactions": delivery.interactions,
        "video_starts": delivery.video_starts,
        "spend_usd": spend,
        "funnel_metrics": {
            "ctr_pct": ctr_pct,
            "cpc_usd": cpc_usd,
            "cpm_usd": cpm_usd,
            "cvr_pct": cvr_pct,
            "funnel_reports": funnel_reports,
        },
        "qualifying_outcomes": q_count,
        "outcome_report_id": auth_out.report_id if auth_out else None,
        "outcome_measurement_definition": auth_out.measurement_definition if auth_out else None,
        "outcome_settles_on": auth_out.settles_on if auth_out else None,
        "primary": {
            "name": req.objective,
            "value": primary_val,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": {
            "name": req.secondary_metric,
            "value": sec_val,
            "unit": "percent",
            "status": sec_status,
            "operator": req.secondary_operator,
            "limit": req.secondary_limit_pct,
            "meets_limit": meets_limit,
            "numerator": sec_num,
            "denominator": sec_den,
            "report_id": auth_sec.report_id if auth_sec else None,
            "window_days": auth_sec.window_days if auth_sec else None,
            "settles_on": auth_sec.settles_on if auth_sec else None,
        },
        "unit_contribution_usd": unit_value,
        "incentive_cost_usd": incentive,
        "net_unit_value_usd": net_unit_value,
        "projected_block_outcomes": projected_outcomes,
        "projected_block_net_value_usd": projected_net_value,
        "active_limit": lim_info,
        "warnings": warnings,
    }


def retrieve_campaign_performance(
    repo: DatasetRepository,
    case_id: str,
    scope_id: Optional[str] = None,
    ad_id: Optional[str] = None,
    include_peer_and_archive: bool = True,
) -> dict[str, Any]:
    """Retrieve and compute all performance metrics for a case at cutoff as_of."""
    req = repo.get_request(case_id)
    brief_ctx = retrieve_client_brief(repo, case_id)
    per_ad_contrib = brief_ctx["parsed_constraints"]["per_ad_signed_contribution_usd"]
    active_limit_map = {
        (l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]
    }

    scopes = repo.scopes_by_case.get(case_id, [])
    if scope_id:
        scopes = [s for s in scopes if s.scope_id == scope_id]

    eligible_performances: list[dict[str, Any]] = []
    ineligible_performances: list[dict[str, Any]] = []

    for sc in scopes:
        dels = repo.deliveries_by_scope.get(sc.scope_id, [])
        for d in dels:
            if ad_id and d.ad_id != ad_id:
                continue
            if d.delivery_date > req.as_of:
                continue
            perf = analyze_delivery(repo, req, d, sc, per_ad_contrib, active_limit_map)
            if sc.eligible == 1:
                eligible_performances.append(perf)
            else:
                ineligible_performances.append(perf)

    # Referenced deliveries in question (e.g. delivery_1963) & peer/archive deliveries for same campaign
    referenced_deliveries: list[dict[str, Any]] = []
    seen_del_ids = {p["delivery_id"] for p in eligible_performances + ineligible_performances}
    for ref_did in brief_ctx["parsed_constraints"]["referenced_deliveries"]:
        if ref_did not in seen_del_ids and ref_did in repo.delivery_by_id:
            d = repo.delivery_by_id[ref_did]
            sc = repo.scope_by_id.get(d.scope_id)
            referenced_deliveries.append(
                analyze_delivery(repo, req, d, sc, per_ad_contrib, active_limit_map)
            )
            seen_del_ids.add(ref_did)

    peer_deliveries: list[dict[str, Any]] = []
    if include_peer_and_archive:
        campaign_ads = repo.ads_by_campaign.get(req.campaign_id, [])
        for ad in campaign_ads:
            if ad.ad_source == "peer":
                for d in repo.deliveries_by_ad.get(ad.ad_id, []):
                    if d.delivery_id not in seen_del_ids and d.delivery_date <= req.as_of:
                        sc = repo.scope_by_id.get(d.scope_id)
                        peer_deliveries.append(
                            analyze_delivery(repo, req, d, sc, per_ad_contrib, active_limit_map)
                        )
                        seen_del_ids.add(d.delivery_id)

    return {
        "case_id": case_id,
        "as_of": req.as_of,
        "objective": req.objective,
        "success_event": req.success_event,
        "eligible_deliveries": eligible_performances,
        "ineligible_deliveries": ineligible_performances,
        "referenced_deliveries": referenced_deliveries,
        "peer_deliveries": peer_deliveries,
    }

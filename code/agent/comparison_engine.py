"""A/B Comparison Analyzer and Proposed Experiment Feasibility Engine."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Optional

from agent.client_retrieval import retrieve_client_brief
from agent.data_loader import DatasetRepository
from agent.performance_analyzer import (
    analyze_delivery,
    evaluate_secondary_operator,
    retrieve_campaign_performance,
)
from agent.schemas import ABTestRow, MarketingRequest


MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _parse_date_phrase(text: str, default_year: int) -> Optional[date]:
    m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m_iso:
        return date.fromisoformat(m_iso.group(1))
    m_mon = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2})(?:,?\s*(\d{4}))?\b",
        text,
        flags=re.IGNORECASE,
    )
    if m_mon:
        mon = MONTH_MAP[m_mon.group(1).lower()]
        day = int(m_mon.group(2))
        yr = int(m_mon.group(3)) if m_mon.group(3) else default_year
        return date(yr, mon, day)
    return None


def _is_pooling_blocked(rows: list[ABTestRow], repo: DatasetRepository, scope_eligible: dict[str, Optional[int]]) -> tuple[bool, str]:
    """Determine if multiple deliveries in one arm cannot be validly pooled."""
    if len(rows) <= 1:
        return False, ""
    methods = " ".join(r.assignment_method.lower() for r in rows)
    if any(
        kw in methods
        for kw in (
            "reconcile within each delivery only",
            "no cross-list",
            "contains repeat",
            "cannot be pooled",
            "recorded separately",
            "outside the assigned",
        )
    ):
        return True, "Assignment audit states deliveries contain overlap/ineligible traffic and cannot be pooled."

    elig_flags = [scope_eligible.get(repo.delivery_by_id[r.delivery_id].scope_id) for r in rows if r.delivery_id in repo.delivery_by_id]
    if any(f == 0 for f in elig_flags) and any(f == 1 for f in elig_flags):
        return True, "Arm mixes eligible and ineligible scopes; cannot pool."
    return False, ""


def _parse_test_slot_specs(
    req: MarketingRequest,
    active_limits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Parse test slot cost, sample capacity, and timing specs from question and active ad_limits."""
    ref_year = int(req.as_of[:4])
    specs: list[dict[str, Any]] = []

    # Check question-level per-arm prices (e.g. "$25 of media for each arm", "$25-per-arm")
    q = req.question
    q_arm_cost = None
    m_arm = re.search(
        r"\$\s*([\d,.]+)\s*(?:of\s+media\s+for\s+each\s+arm|per\s+arm|per\s+proposed\s+test\s+arm|-per-arm)",
        q,
        flags=re.IGNORECASE,
    )
    if m_arm:
        q_arm_cost = float(m_arm.group(1).replace(",", ""))

    # Check question-level deadline ("report by January 31", "before ...")
    q_deadline: Optional[date] = None
    m_dl = re.search(r"(?:report|results?|settle)\s+(?:in\s+time\s+)?by\s+([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?|\d{4}-\d{2}-\d{2})", q, flags=re.IGNORECASE)
    if m_dl:
        q_deadline = _parse_date_phrase(m_dl.group(1), ref_year)

    seen_reasons: set[str] = set()
    for lim in active_limits:
        for reason in lim.get("all_visible_reasons", [lim.get("reason", "")]):
            if not reason or reason in seen_reasons:
                continue
            seen_reasons.add(reason)
            rl = reason.lower()

            # Pattern 1: Standard vs Accelerated dual slots inside one reason
            if "standard costs" in rl and "accelerated costs" in rl:
                start_dt = _parse_date_phrase(reason, ref_year) or date.fromisoformat(req.as_of)
                m_rev = re.search(r"allow\s+(?:two|(\d+))\s+more\s+days", rl)
                review_days = 2 if "two" in rl else (int(m_rev.group(1)) if m_rev and m_rev.group(1) else 2)
                for slot_name, pat in [
                    ("Standard", r"Standard costs \$([\d,.]+) total, needs (\d+) assigned users per arm, has (\d+) available per arm in total, and delivers (\d+) per arm per day"),
                    ("Accelerated", r"Accelerated costs \$([\d,.]+) total, needs (\d+) per arm, can deliver (\d+) per arm per day, and has (\d+) approved unique users per arm in total"),
                ]:
                    sm = re.search(pat, reason)
                    if sm:
                        cost = float(sm.group(1).replace(",", ""))
                        needed = int(sm.group(2))
                        if slot_name == "Standard":
                            avail = int(sm.group(3))
                            per_day = int(sm.group(4))
                        else:
                            per_day = int(sm.group(3))
                            avail = int(sm.group(4))
                        del_days = math.ceil(needed / max(1, per_day))
                        result_dt = start_dt + timedelta(days=del_days + review_days)
                        fits_cap = avail >= needed
                        fits_dl = fits_cap and (result_dt <= q_deadline if q_deadline else True)
                        specs.append(
                            {
                                "slot_name": slot_name,
                                "source_id": lim["limit_id"],
                                "estimated_cost_usd": cost,
                                "needed_per_arm": needed,
                                "available_per_arm": avail,
                                "per_day_per_arm": per_day,
                                "delivery_days": del_days,
                                "review_days": review_days,
                                "start_date": start_dt.isoformat(),
                                "result_date": result_dt.isoformat(),
                                "deadline_date": q_deadline.isoformat() if q_deadline else None,
                                "fits_capacity": fits_cap,
                                "fits_deadline": fits_dl,
                            }
                        )
                continue

            # Pattern 2: Single signed test slot ("agreed media floor is $22 for each arm and the experiment readout setup is $6 once")
            m_floor = re.search(r"(?:media\s+floor\s+is|Media\s+is)\s+\$\s*([\d,.]+)\s+(?:for\s+each\s+arm|per\s+arm)", reason, flags=re.IGNORECASE)
            if m_floor:
                per_arm = float(m_floor.group(1).replace(",", ""))
                m_setup = re.search(r"setup\s+is\s+\$\s*([\d,.]+)", reason, flags=re.IGNORECASE)
                setup_fee = float(m_setup.group(1).replace(",", "")) if m_setup else 0.0
                total_cost = 2.0 * per_arm + setup_fee

                start_dt = _parse_date_phrase(reason, ref_year)
                m_need = re.search(r"(?:book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible", reason, flags=re.IGNORECASE)
                m_avail = re.search(r"with\s+(\d+)\s+available\s+per\s+arm", reason, flags=re.IGNORECASE)
                m_day = re.search(r"(?:and|assign)\s+(\d+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day", reason, flags=re.IGNORECASE)
                m_rev = re.search(r"allow\s+(two|\d+)\s+days\s+after\s+delivery", reason, flags=re.IGNORECASE)
                review_days = 2 if (m_rev and m_rev.group(1).lower() == "two") else (int(m_rev.group(1)) if m_rev else 2)

                fits_dl: Optional[bool] = None
                result_dt_str: Optional[str] = None
                del_days: Optional[int] = None
                if start_dt and m_need and m_day:
                    needed = int(m_need.group(1))
                    avail = int(m_avail.group(1)) if m_avail else needed
                    per_day = int(m_day.group(1))
                    del_days = math.ceil(needed / max(1, per_day))
                    result_dt = start_dt + timedelta(days=del_days + review_days)
                    result_dt_str = result_dt.isoformat()
                    if q_deadline:
                        fits_dl = (avail >= needed) and (result_dt <= q_deadline)
                    else:
                        fits_dl = avail >= needed

                specs.append(
                    {
                        "slot_name": "Signed test slot",
                        "source_id": lim["limit_id"],
                        "estimated_cost_usd": total_cost,
                        "per_arm_cost_usd": per_arm,
                        "setup_fee_usd": setup_fee,
                        "start_date": start_dt.isoformat() if start_dt else None,
                        "delivery_days": del_days,
                        "review_days": review_days,
                        "result_date": result_dt_str,
                        "deadline_date": q_deadline.isoformat() if q_deadline else None,
                        "fits_deadline": fits_dl,
                    }
                )

    if not specs and q_arm_cost is not None:
        specs.append(
            {
                "slot_name": "Question-specified test",
                "source_id": req.case_id,
                "estimated_cost_usd": 2.0 * q_arm_cost,
                "per_arm_cost_usd": q_arm_cost,
                "setup_fee_usd": 0.0,
                "fits_deadline": None,
            }
        )
    return specs


def analyze_ab_comparisons(
    repo: DatasetRepository,
    case_id: str,
    unallocated_budget_usd: Optional[float] = None,
) -> dict[str, Any]:
    """Analyze completed A/B tests linked to case deliveries and evaluate proposed tests."""
    req = repo.get_request(case_id)
    brief_ctx = retrieve_client_brief(repo, case_id)
    perf_ctx = retrieve_campaign_performance(repo, case_id)

    per_ad_contrib = brief_ctx["parsed_constraints"]["per_ad_signed_contribution_usd"]
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]}
    scope_eligible = {s.scope_id: s.eligible for s in repo.scopes_by_case.get(case_id, [])}

    case_deliveries = [
        d
        for sc in repo.scopes_by_case.get(case_id, [])
        for d in repo.deliveries_by_scope.get(sc.scope_id, [])
        if d.delivery_date <= req.as_of
    ]
    comp_ids: list[str] = []
    seen_comp: set[str] = set()
    for d in case_deliveries:
        for ab in repo.ab_tests_by_delivery.get(d.delivery_id, []):
            if ab.reported_on <= req.as_of and ab.comparison_id not in seen_comp:
                seen_comp.add(ab.comparison_id)
                comp_ids.append(ab.comparison_id)

    analyzed_tests: list[dict[str, Any]] = []
    for cid in comp_ids:
        rows = [r for r in repo.ab_tests_by_comp[cid] if r.reported_on <= req.as_of]
        by_arm: dict[str, list[ABTestRow]] = {}
        for r in rows:
            by_arm.setdefault(r.arm_id, []).append(r)

        arm_summaries: list[dict[str, Any]] = []
        pooling_notes: list[str] = []
        for arm_id in sorted(by_arm):
            arm_rows = by_arm[arm_id]
            blocked, reason = _is_pooling_blocked(arm_rows, repo, scope_eligible)
            if blocked:
                pooling_notes.append(f"{arm_id}: {reason}")
                # Use eligible-scope delivery if present
                elig_rows = [
                    ar for ar in arm_rows
                    if ar.delivery_id in repo.delivery_by_id
                    and scope_eligible.get(repo.delivery_by_id[ar.delivery_id].scope_id) == 1
                ]
                chosen_rows = elig_rows if elig_rows else arm_rows[:1]
            else:
                chosen_rows = arm_rows

            del_perfs = []
            for ar in chosen_rows:
                d = repo.delivery_by_id.get(ar.delivery_id)
                if d:
                    sc = repo.scope_by_id.get(d.scope_id)
                    del_perfs.append(analyze_delivery(repo, req, d, sc, per_ad_contrib, active_limit_map))

            tot_spend = sum(p["spend_usd"] for p in del_perfs)
            all_confirmed_out = all(p["qualifying_outcomes"] is not None for p in del_perfs) and len(del_perfs) > 0
            tot_out = sum(p["qualifying_outcomes"] for p in del_perfs if p["qualifying_outcomes"] is not None) if all_confirmed_out else None

            sec_nums = [p["secondary"]["numerator"] for p in del_perfs]
            sec_dens = [p["secondary"]["denominator"] for p in del_perfs]
            if all(n is not None for n in sec_nums) and sum(d or 0 for d in sec_dens) > 0:
                s_num = sum(int(n) for n in sec_nums if n is not None)
                s_den = sum(int(d) for d in sec_dens if d is not None)
                s_rate = round((s_num / s_den) * 100.0, 2)
                s_meets = evaluate_secondary_operator(s_rate, req.secondary_operator, req.secondary_limit_pct)
                s_status = "confirmed"
            else:
                s_num, s_den, s_rate, s_meets = None, None, None, None
                s_status = "pending" if any(p["secondary"]["status"] == "pending" for p in del_perfs) else "unavailable"

            cpo = round(tot_spend / tot_out, 2) if (tot_out is not None and tot_out > 0) else None
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({p["ad_id"] for p in del_perfs}),
                    "delivery_ids": [p["delivery_id"] for p in del_perfs],
                    "pooled": len(chosen_rows) > 1 and not blocked,
                    "pooling_blocked": blocked,
                    "spend_usd": round(tot_spend, 2),
                    "qualifying_outcomes": tot_out,
                    "cost_per_outcome_usd": cpo,
                    "secondary_rate_pct": s_rate,
                    "secondary_numerator": s_num,
                    "secondary_denominator": s_den,
                    "secondary_status": s_status,
                    "meets_limit": s_meets,
                    "changed_element": arm_rows[0].changed_element,
                    "held_fixed": arm_rows[0].held_fixed,
                    "assignment_method": arm_rows[0].assignment_method,
                }
            )

        # Check confounding across arms
        changed_texts = " ".join(a["changed_element"].lower() for a in arm_summaries)
        ad_ids_all = [aid for a in arm_summaries for aid in a["ad_ids"]]
        confounded = False
        confound_reason = ""
        if "both" in changed_texts and ("and" in changed_texts or "flavor" in changed_texts):
            confounded = True
            confound_reason = "Multiple creative elements varied simultaneously; lift cannot be credited to a single element."

        analyzed_tests.append(
            {
                "comparison_id": cid,
                "arms": arm_summaries,
                "pooling_notes": pooling_notes,
                "confounded": confounded,
                "confound_reason": confound_reason,
                "reported_on": rows[0].reported_on if rows else None,
            }
        )

    test_slots = _parse_test_slot_specs(req, brief_ctx["active_ad_limits"])
    if unallocated_budget_usd is not None:
        for sp in test_slots:
            sp["available_for_test_usd"] = round(unallocated_budget_usd, 2)
            sp["fits_budget"] = unallocated_budget_usd + 1e-9 >= sp["estimated_cost_usd"]

    return {
        "case_id": case_id,
        "as_of": req.as_of,
        "analyzed_comparisons": analyzed_tests,
        "proposed_test_slots": test_slots,
    }

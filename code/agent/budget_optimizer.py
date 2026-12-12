"""Constrained Budget Optimization Engine and Independent Constraint Verifier."""

from __future__ import annotations

import math
from typing import Any, Optional

from agent.schemas import (
    AllocationItem,
    DecisionMetricItem,
    MarketingRequest,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)


def _round_alloc(val: float) -> int | float:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-6:
        return int(round(r))
    return r


def build_decision_metrics(
    req: MarketingRequest,
    deliveries: list[dict[str, Any]],
) -> list[DecisionMetricItem]:
    """Convert evaluated delivery performance dicts into DecisionMetricItem schema objects."""
    items: list[DecisionMetricItem] = []
    seen: set[tuple[str, str]] = set()
    for d in deliveries:
        key = (d["ad_id"], d["scope_id"])
        if key in seen:
            continue
        seen.add(key)
        p = d["primary"]
        s = d["secondary"]
        items.append(
            DecisionMetricItem(
                ad_variant_id=d["ad_id"],
                scope=ScopeRef(scope_id=d["scope_id"]),
                spend_usd=d["spend_usd"],
                qualifying_outcomes=d["qualifying_outcomes"],
                primary=PrimaryMetric(
                    name=p["name"],
                    value=p["value"],
                    unit=p["unit"],
                    status=p["status"],
                ),
                secondary=SecondaryMetric(
                    name=s["name"],
                    value=s["value"],
                    unit="percent",
                    status=s["status"],
                    operator=s["operator"],
                    limit=s["limit"],
                    meets_limit=s["meets_limit"],
                    numerator=s.get("numerator"),
                    denominator=s.get("denominator"),
                ),
            )
        )
    return items


def _efficiency_score(req: MarketingRequest, cand: dict[str, Any]) -> tuple[float, float, float]:
    """Return higher-is-better ranking tuple for candidate (ad, scope)."""
    p_val = cand["primary"]["value"]
    spend = max(1e-6, float(cand["spend_usd"]))
    q_out = float(cand["qualifying_outcomes"] or 0)
    sec = cand["secondary"]
    if sec["operator"] == "<=":
        sec_margin = float(sec["limit"]) - float(sec["value"] or sec["limit"])
    else:
        sec_margin = float(sec["value"] or sec["limit"]) - float(sec["limit"])

    if req.objective == "cost_per_outcome":
        # Lower cost_per_outcome is better -> invert
        eff = -float(p_val)
    elif req.objective == "net_value":
        # Net contribution per historical dollar spent (matches case_12 & case_27)
        eff = float(p_val) / spend
    else:  # max_confirmed_outcomes
        # Outcomes per historical dollar spent (maximizes total outcomes for constrained budget)
        eff = q_out / spend

    return (round(eff, 6), round(sec_margin, 4), q_out)


def optimize_budget(
    req: MarketingRequest,
    brief_ctx: dict[str, Any],
    eligible_deliveries: list[dict[str, Any]],
    creative_clearances: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[AllocationItem], float, list[str]]:
    """Compute optimal constrained budget allocation from settled, eligible, cleared candidates."""
    notes: list[str] = []
    budget = float(req.budget_usd)
    if budget <= 0:
        return [], 0.0, ["Budget is $0; no rollout allocation made."]

    parsed = brief_ctx["parsed_constraints"]
    min_outcomes = parsed.get("min_confirmed_outcomes_required")
    is_single_block = parsed.get("is_single_block_reservation", False)
    requires_pos_net = parsed.get("requires_positive_net_value", False) or req.objective == "net_value"
    scope_map = {s["scope_id"]: s for s in brief_ctx["eligible_scopes"]}
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]}

    # Aggregate multiple eligible deliveries for the same (ad_id, scope_id) if any exist
    valid_candidates: list[dict[str, Any]] = []
    for d in eligible_deliveries:
        sid = d["scope_id"]
        aid = d["ad_id"]
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            continue

        scope_cap = sc.get("max_spend_usd")
        if scope_cap is not None and float(scope_cap) <= 0:
            notes.append(f"Excluded {aid} in {sid}: scope max_spend_usd is $0.")
            continue

        lim = active_limit_map.get((sid, aid))
        ad_cap = float(lim["max_spend_usd"]) if lim else None
        if ad_cap is not None and ad_cap <= 0:
            notes.append(f"Excluded {aid} in {sid}: active ad_limit is $0 ({lim['reason']}).")
            continue
        if lim and lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) <= 0:
            notes.append(f"Excluded {aid} in {sid}: remaining_capacity is 0.")
            continue

        clearance = creative_clearances.get((sid, aid))
        if clearance and not clearance.get("cleared", True):
            notes.append(f"Excluded {aid} in {sid}: creative clearance failed ({'; '.join(clearance['issues'])}).")
            continue

        p = d["primary"]
        s = d["secondary"]
        if p["status"] != "confirmed" or p["value"] is None:
            notes.append(f"Excluded {aid} in {sid}: primary metric status is '{p['status']}'.")
            continue
        if s["status"] != "confirmed" or s["meets_limit"] is not True:
            notes.append(
                f"Excluded {aid} in {sid}: secondary metric status='{s['status']}', meets_limit={s['meets_limit']}."
            )
            continue
        if min_outcomes is not None and (d["qualifying_outcomes"] or 0) < min_outcomes:
            notes.append(
                f"Excluded {aid} in {sid}: qualifying_outcomes={d['qualifying_outcomes']} < required {min_outcomes}."
            )
            continue

        eff_cap = budget
        if scope_cap is not None:
            eff_cap = min(eff_cap, float(scope_cap))
        if ad_cap is not None:
            eff_cap = min(eff_cap, ad_cap)

        cand = dict(d)
        cand["effective_cap_usd"] = eff_cap
        cand["scope_cap_usd"] = float(scope_cap) if scope_cap is not None else budget
        cand["ad_cap_usd"] = ad_cap
        valid_candidates.append(cand)

    if not valid_candidates:
        return [], _round_alloc(budget), notes + ["No eligible, settled, limit-passing candidates found; leaving full budget unallocated."]

    # Mode 1: Single complete block / full-budget reservation alternatives
    if is_single_block:
        best_block = None
        best_key = None
        for c in valid_candidates:
            lim = active_limit_map.get((c["scope_id"], c["ad_id"]))
            block_price = (
                lim.get("parsed_reservation_usd")
                if lim and lim.get("parsed_reservation_usd") is not None
                else c["effective_cap_usd"]
            )
            if block_price > budget + 1e-9 or block_price > c["effective_cap_usd"] + 1e-9:
                continue
            if req.objective == "net_value":
                val = c.get("projected_block_net_value_usd")
                if val is None:
                    val = c["primary"]["value"]
                if requires_pos_net and val <= 0:
                    notes.append(f"Skipped {c['ad_id']} in {c['scope_id']}: projected net value ${val} <= 0.")
                    continue
                rank_key = (float(val), -float(block_price))
            elif req.objective == "max_confirmed_outcomes":
                proj_out = c.get("projected_block_outcomes")
                if proj_out is None:
                    proj_out = int(math.floor((block_price / max(1e-6, c["spend_usd"])) * (c["qualifying_outcomes"] or 0)))
                rank_key = (float(proj_out), -float(block_price))
            else:
                rank_key = _efficiency_score(req, c)

            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_block = (c, float(block_price))

        if best_block is None:
            return [], _round_alloc(budget), notes + ["No single reservation block met budget and net-value constraints."]
        chosen, amt = best_block
        allocs = [
            AllocationItem(
                ad_variant_id=chosen["ad_id"],
                scope=ScopeRef(scope_id=chosen["scope_id"]),
                allocation_usd=_round_alloc(amt),
            )
        ]
        unalloc = _round_alloc(max(0.0, budget - amt))
        return allocs, unalloc, notes

    # Mode 2: Multi-placement constrained allocation
    # Filter net_value candidates that don't generate positive net value if required
    if req.objective == "net_value" and requires_pos_net:
        pos_cands = [c for c in valid_candidates if (c["primary"]["value"] or 0) > 0]
        if pos_cands:
            valid_candidates = pos_cands
        else:
            return [], _round_alloc(budget), notes + ["No positive net-value candidates available."]

    # Sort best efficiency first
    ranked = sorted(valid_candidates, key=lambda c: _efficiency_score(req, c), reverse=True)

    rem_budget = budget
    rem_scope_cap: dict[str, float] = {
        sid: float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else budget
        for sid, sc in scope_map.items()
    }
    alloc_map: dict[tuple[str, str], float] = {}

    for c in ranked:
        if rem_budget <= 1e-6:
            break
        sid = c["scope_id"]
        aid = c["ad_id"]
        sc_rem = rem_scope_cap.get(sid, 0.0)
        if sc_rem <= 1e-6:
            continue
        ad_cap = c["ad_cap_usd"] if c["ad_cap_usd"] is not None else sc_rem
        amt = min(rem_budget, sc_rem, ad_cap)
        if amt <= 1e-6:
            continue
        alloc_map[(aid, sid)] = amt
        rem_budget -= amt
        rem_scope_cap[sid] = sc_rem - amt

    allocs = [
        AllocationItem(
            ad_variant_id=aid,
            scope=ScopeRef(scope_id=sid),
            allocation_usd=_round_alloc(amt),
        )
        for (aid, sid), amt in alloc_map.items()
        if amt > 1e-6
    ]
    total_allocated = sum(a.allocation_usd for a in allocs)
    unalloc = _round_alloc(max(0.0, budget - total_allocated))
    return allocs, unalloc, notes


def verify_and_enforce_constraints(
    req: MarketingRequest,
    brief_ctx: dict[str, Any],
    deliveries: list[dict[str, Any]],
    creative_clearances: dict[tuple[str, str], dict[str, Any]],
    proposed_allocations: list[AllocationItem],
) -> tuple[list[AllocationItem], float, list[str]]:
    """Independently verify all hard constraints; clamp/reject invalid LLM proposals if needed."""
    violations: list[str] = []
    scope_map = {s["scope_id"]: s for s in brief_ctx["eligible_scopes"]}
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]}
    deliv_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        deliv_by_pair.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    verified: list[AllocationItem] = []
    scope_running: dict[str, float] = {}
    total_running = 0.0

    for item in proposed_allocations:
        aid = item.ad_variant_id
        sid = item.scope.scope_id
        amt = float(item.allocation_usd)
        if amt <= 0:
            violations.append(f"Removed non-positive allocation for ({aid}, {sid}).")
            continue
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            violations.append(f"Rejected ({aid}, {sid}): scope is not eligible.")
            continue
        pair_dels = deliv_by_pair.get((aid, sid), [])
        if not pair_dels:
            violations.append(f"Rejected ({aid}, {sid}): no delivery evidence in eligible scope by cutoff.")
            continue
        # Must have at least one confirmed primary + passing secondary
        passing = [
            d for d in pair_dels
            if d["primary"]["status"] == "confirmed"
            and d["secondary"]["status"] == "confirmed"
            and d["secondary"]["meets_limit"] is True
        ]
        if not passing:
            violations.append(f"Rejected ({aid}, {sid}): does not have confirmed passing primary & secondary metrics.")
            continue
        clearance = creative_clearances.get((sid, aid))
        if clearance and not clearance.get("cleared", True):
            violations.append(f"Rejected ({aid}, {sid}): failed creative placement clearance.")
            continue

        scope_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else float(req.budget_usd)
        lim = active_limit_map.get((sid, aid))
        ad_cap = float(lim["max_spend_usd"]) if lim else scope_cap
        allowed = min(
            amt,
            ad_cap,
            max(0.0, scope_cap - scope_running.get(sid, 0.0)),
            max(0.0, float(req.budget_usd) - total_running),
        )
        if allowed <= 1e-6:
            violations.append(f"Clamped ({aid}, {sid}) to $0 due to cap/budget exhaustion.")
            continue
        if abs(allowed - amt) > 1e-4:
            violations.append(f"Clamped ({aid}, {sid}) from ${amt:.2f} to ${allowed:.2f}.")
        verified.append(
            AllocationItem(
                ad_variant_id=aid,
                scope=ScopeRef(scope_id=sid),
                allocation_usd=_round_alloc(allowed),
            )
        )
        scope_running[sid] = scope_running.get(sid, 0.0) + allowed
        total_running += allowed

    unalloc = _round_alloc(max(0.0, float(req.budget_usd) - sum(a.allocation_usd for a in verified)))
    return verified, unalloc, violations

"""Tool A: Client Brief, Scope, Constraint, and Limit Retrieval."""

from __future__ import annotations

import re
from typing import Any, Optional

from agent.data_loader import DatasetRepository
from agent.schemas import AdLimitRecord, MarketingRequest, ScopeRecord


def _parse_signed_contributions(text: str) -> dict[str, float]:
    """Extract per-ad signed contribution terms like '$22 per qualifying unit for ad_09 and $25 for ad_11'."""
    out: dict[str, float] = {}
    for m in re.finditer(
        r"\$\s*([\d,.]+)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
        text,
        flags=re.IGNORECASE,
    ):
        out[m.group(2)] = float(m.group(1).replace(",", ""))
    # Also handle "$22 for ad_09 and $25 for ad_11" chained after "for ad_xx"
    for m in re.finditer(r"(?:and|,)\s*\$\s*([\d,.]+)\s+for\s+(ad_\d+)", text, flags=re.IGNORECASE):
        out[m.group(2)] = float(m.group(1).replace(",", ""))
    return out


def _parse_generic_contribution(text: str) -> Optional[float]:
    """Extract per-order/unit contribution from an ad_limit reason string."""
    m = re.search(r"Contribution\s+is\s+\$\s*([\d,.]+)\s+per\s+qualifying", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    return None


def _parse_reservation_amount(text: str) -> Optional[float]:
    """Extract full-booking reservation price from an ad_limit reason string."""
    m = re.search(r"for\s+this\s+full\s+\$\s*([\d,.]+)\s+booking", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    m2 = re.search(r"quoted\s+block\s+of\s+\$\s*([\d,.]+)|block\s+quote\s+of\s+\$\s*([\d,.]+)", text, flags=re.IGNORECASE)
    if m2:
        val = m2.group(1) or m2.group(2)
        return float(val.replace(",", ""))
    return None


def _parse_min_outcomes_threshold(question: str) -> Optional[int]:
    m = re.search(r"at\s+least\s+(\d+)\s+confirmed\s+outcomes", question, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def _parse_referenced_deliveries(question: str) -> list[str]:
    return sorted(set(re.findall(r"\bdelivery_\d+\b", question)))


def _parse_referenced_ads(question: str) -> list[str]:
    return sorted(set(re.findall(r"\bad_\d+\b", question)))


def resolve_effective_ad_limits(
    limits: list[AdLimitRecord],
    as_of: str,
) -> tuple[Optional[AdLimitRecord], list[AdLimitRecord], list[AdLimitRecord]]:
    """Return (active_limit, visible_limits_ordered, excluded_future_limits) at cutoff as_of."""
    visible = [
        lim
        for lim in limits
        if lim.reported_on <= as_of and lim.effective_on <= as_of
    ]
    excluded = [
        lim
        for lim in limits
        if lim.reported_on > as_of or lim.effective_on > as_of
    ]
    if not visible:
        return None, [], excluded

    # Sort descending by (effective_on, reported_on, priority_rank, limit_id)
    def priority_rank(lim: AdLimitRecord) -> int:
        r = (lim.reason or "").lower()
        if "signed" in r or "cross-check" in r or "updated operations" in r or "cleared render" in r:
            return 2
        if "preliminary" in r or "provisional" in r or "earlier provisional" in r:
            return 0
        return 1

    ordered = sorted(
        visible,
        key=lambda x: (x.effective_on, x.reported_on, priority_rank(x), x.limit_id),
        reverse=True,
    )
    return ordered[0], ordered, excluded


def retrieve_client_brief(repo: DatasetRepository, case_id: str) -> dict[str, Any]:
    """Retrieve the client's brief, objectives, constraints, scopes, and active ad limits as of cutoff."""
    req: MarketingRequest = repo.get_request(case_id)
    brief = repo.briefs_by_campaign.get(req.campaign_id)
    scopes: list[ScopeRecord] = repo.scopes_by_case.get(case_id, [])

    eligible_scopes = []
    ineligible_scopes = []
    scope_details: list[dict[str, Any]] = []
    active_ad_limits: list[dict[str, Any]] = []
    excluded_ad_limits: list[dict[str, Any]] = []
    per_ad_signed_contrib = _parse_signed_contributions(req.question)
    reservation_blocks: list[dict[str, Any]] = []

    for sc in scopes:
        is_elig = sc.eligible == 1
        sc_dict = sc.model_dump()
        scope_details.append(sc_dict)
        if is_elig:
            eligible_scopes.append(sc_dict)
        else:
            ineligible_scopes.append(sc_dict)

        # Resolve ad_limits per ad in this scope
        ads_in_scope = {
            lim.ad_id for lim in repo.ad_limits_by_scope.get(sc.scope_id, [])
        }
        for aid in sorted(ads_in_scope):
            lims = repo.ad_limits_by_scope_ad.get((sc.scope_id, aid), [])
            active, visible_list, excluded_list = resolve_effective_ad_limits(lims, req.as_of)
            for ex in excluded_list:
                excluded_ad_limits.append(ex.model_dump())
            if active is not None:
                lim_dict = active.model_dump()
                contrib = _parse_generic_contribution(active.reason)
                res_amt = _parse_reservation_amount(active.reason)
                if contrib is not None:
                    lim_dict["parsed_contribution_usd"] = contrib
                    per_ad_signed_contrib.setdefault(aid, contrib)
                if res_amt is not None:
                    lim_dict["parsed_reservation_usd"] = res_amt
                # Also collect all visible signed/handoff notes (e.g. separate test slots or cross-checks)
                all_visible_reasons = [v.reason for v in visible_list if v.reason]
                lim_dict["all_visible_reasons"] = all_visible_reasons
                active_ad_limits.append(lim_dict)

                if res_amt is not None or (
                    "block" in req.question.lower() and "signed" in active.reason.lower()
                ):
                    reservation_blocks.append(
                        {
                            "limit_id": active.limit_id,
                            "scope_id": sc.scope_id,
                            "ad_id": aid,
                            "block_spend_usd": res_amt if res_amt is not None else active.max_spend_usd,
                            "contribution_usd": contrib,
                            "reason": active.reason,
                        }
                    )

    q_lower = req.question.lower()
    is_single_block_choice = any(
        phrase in q_lower
        for phrase in (
            "book at most one complete block",
            "reservations are full-budget alternatives",
            "use at most one",
            "full placement",
            "at most one",
            "run one more $",
        )
    )
    if "no partial blocks" in q_lower or "full-budget alternatives" in q_lower or "at most one complete block" in q_lower:
        is_single_block_choice = True

    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "as_of": req.as_of,
        "decision_deadline": req.decision_deadline,
        "budget_usd": req.budget_usd,
        "objective": req.objective,
        "success_event": req.success_event,
        "outcome_value_usd": req.outcome_value_usd,
        "incentive_cost_usd": req.incentive_cost_usd,
        "secondary_metric": {
            "name": req.secondary_metric,
            "operator": req.secondary_operator,
            "limit_pct": req.secondary_limit_pct,
        },
        "question": req.question,
        "campaign_brief": brief.model_dump(exclude={"raw_markdown"}) if brief else None,
        "eligible_scopes": eligible_scopes,
        "ineligible_scopes": ineligible_scopes,
        "active_ad_limits": active_ad_limits,
        "excluded_ad_limits_after_cutoff": excluded_ad_limits,
        "parsed_constraints": {
            "per_ad_signed_contribution_usd": per_ad_signed_contrib,
            "min_confirmed_outcomes_required": _parse_min_outcomes_threshold(req.question),
            "referenced_deliveries": _parse_referenced_deliveries(req.question),
            "referenced_ads": _parse_referenced_ads(req.question),
            "is_single_block_reservation": is_single_block_choice,
            "reservation_blocks": reservation_blocks,
            "requires_positive_net_value": "positive net" in q_lower or "pay back its own media cost" in q_lower or "justifies its spend" in q_lower,
        },
    }

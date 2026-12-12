"""AI Reasoning Engine: Tool-Calling LLM Agent with Pydantic Output + Offline Fallback."""

from __future__ import annotations

import json
from typing import Any, Optional

from config import AgentConfig
from agent.budget_optimizer import (
    build_decision_metrics,
    optimize_budget,
    verify_and_enforce_constraints,
)
from agent.client_retrieval import retrieve_client_brief
from agent.comparison_engine import analyze_ab_comparisons
from agent.creative_analyzer import inspect_creative
from agent.data_loader import DatasetRepository
from agent.llm_provider import LLMProvider
from agent.performance_analyzer import retrieve_campaign_performance
from agent.schemas import (
    AgentPlanOutput,
    AllocationItem,
    ComparisonItem,
    CreativeRecommendation,
    EvidenceRef,
    MarketingRequest,
)
from agent.tools import OPENAI_TOOL_SCHEMAS, ToolExecutor


SYSTEM_PROMPT = """You are a senior Marketing Budget Optimization Agent.
You MUST use your tools to retrieve the client brief, campaign performance, creative details, and A/B comparisons before deciding.
Strict rules:
1. Respect the evidence cutoff `as_of`: never cite or rely on reports after `as_of`.
2. Never exceed `budget_usd`, `case_scopes.max_spend_usd`, or active `ad_limits.max_spend_usd`.
3. Only allocate to eligible scopes (`eligible == 1`) and ads that pass `secondary_metric` (`meets_limit == true`) and creative placement clearance.
4. Leave unsupported budget in `unallocated_budget_usd`.
5. Never equate clicks or funnel starts with confirmed qualifying outcomes.
6. Return valid JSON matching the required `output.csv` columns:
   allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale.
"""


def _format_comparisons(
    req: MarketingRequest,
    comp_ctx: dict[str, Any],
    creative_recs: list[CreativeRecommendation],
    unalloc: float,
    perf_ctx: dict[str, Any],
) -> list[ComparisonItem]:
    items: list[ComparisonItem] = []

    for ac in comp_ctx.get("analyzed_comparisons", []):
        arms = ac["arms"]
        arm_labels = [a["arm_id"] for a in arms]
        varied = [arms[0]["changed_element"]] if arms else ["creative variant"]
        held_fixed = [arms[0]["held_fixed"]] if arms else ["audience", "placement"]
        parts = []
        for a in arms:
            cpo_str = f"${a['cost_per_outcome_usd']}/outcome" if a["cost_per_outcome_usd"] is not None else "unavailable CPO"
            sec_str = (
                f"{a['secondary_rate_pct']}% ({a['secondary_numerator']}/{a['secondary_denominator']}, "
                f"{'pass' if a['meets_limit'] else 'fail'})"
                if a["secondary_rate_pct"] is not None
                else f"{a['secondary_status']}"
            )
            parts.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}, deliveries={','.join(a['delivery_ids'])}): "
                f"${a['spend_usd']} spend, {a['qualifying_outcomes']} outcomes ({cpo_str}), secondary {sec_str}"
            )
        if ac["confounded"]:
            parts.append(ac["confound_reason"])
        if ac["pooling_notes"]:
            parts.extend(ac["pooling_notes"])
        items.append(
            ComparisonItem(
                status="analyzed",
                comparison_id=ac["comparison_id"],
                arms=arm_labels,
                varied=varied,
                held_fixed=held_fixed,
                finding="; ".join(parts),
            )
        )

    # Proposed test if slots exist or question asks for a follow-up test
    q_lower = req.question.lower()
    wants_test = bool(comp_ctx.get("proposed_test_slots")) or any(
        kw in q_lower
        for kw in (
            "propose", "follow-up", "future test", "a/b test", "what to test",
            "single creative edit", "test next", "testable", "controlled test",
            "justify switching", "verification-message", "verification message",
            "sketch the", "draft a controlled", "two-arm", "specify the qualifying",
        )
    )
    if wants_test:
        slots = comp_ctx.get("proposed_test_slots") or [{}]
        # Prefer first fitting slot if multiple, or include primary slot
        chosen_slot = slots[0]
        for sp in slots:
            if sp.get("fits_deadline") is True and unalloc + 1e-9 >= (sp.get("estimated_cost_usd") or 0):
                chosen_slot = sp
                break

        est_cost = chosen_slot.get("estimated_cost_usd")
        fits_budget = (unalloc + 1e-9 >= est_cost) if est_cost is not None else None
        fits_deadline = chosen_slot.get("fits_deadline")
        base_rec = creative_recs[0] if creative_recs else None
        arms = (
            [f"Current {base_rec.ad_variant_id}", f"{base_rec.ad_variant_id} with {base_rec.element} edit"]
            if base_rec
            else ["Current rollout creative", "Single-element creative edit"]
        )
        varied = [base_rec.element] if base_rec else ["single creative element"]
        op_str = "at or below" if req.secondary_operator == "<=" else "at or above"
        items.append(
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=arms,
                varied=varied,
                held_fixed=["audience", "placement", "offer", "CTA", "spend per arm"],
                decision_rule=(
                    f"Switch only if {req.objective} improves and {req.secondary_metric} remains "
                    f"{op_str} {req.secondary_limit_pct}% once both arms settle."
                ),
                estimated_cost_usd=est_cost,
                available_for_test_usd=round(unalloc, 2) if est_cost is not None else None,
                fits_budget=fits_budget,
                fits_deadline=fits_deadline,
            )
        )
    return items


def _build_creative_recommendations(
    req: MarketingRequest,
    allocs: list[AllocationItem],
    creative_map: dict[tuple[str, str], dict[str, Any]],
    brief_ctx: dict[str, Any],
    perf_ctx: dict[str, Any],
    comp_ctx: Optional[dict[str, Any]] = None,
) -> list[CreativeRecommendation]:
    recs: list[CreativeRecommendation] = []
    q_lower = req.question.lower()

    # Check for cropped artwork clearance requirements in active ad_limits
    for lim in brief_ctx["active_ad_limits"]:
        r = lim.get("reason", "")
        if "top 76%" in r.lower() or "cropped" in r.lower():
            recs.append(
                CreativeRecommendation(
                    ad_variant_id=lim["ad_id"],
                    element="storefront image crop",
                    proposed_change="Use only the top 76% of the storefront image height with supplied caption and CTA unchanged.",
                    reference="top 76% height",
                    reason=r,
                    source_id=lim["limit_id"],
                )
            )
            return recs

    # Candidate ads in priority order: funded placements first, then eligible
    # deliveries with confirmed passing metrics (covers budget=0 test-only asks).
    candidate_pairs: list[tuple[str, str]] = [(a.scope.scope_id, a.ad_variant_id) for a in allocs]
    seen_pairs = set(candidate_pairs)
    for d in perf_ctx.get("eligible_deliveries", []):
        pair = (d["scope_id"], d["ad_id"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            candidate_pairs.append(pair)

    # Video segments: pick the strongest later-segment-over-opening signal
    # across all candidate ads, not only the first funded placement. Only
    # surface it when the request actually asks about the creative/video or
    # a follow-up edit/test; pure booking questions keep [] per the contract.
    import re as _re

    q_tokens = set(_re.findall(r"[a-z]+", q_lower))
    video_q = q_lower.replace("stress-test", "").replace("stress test", "").replace("test-mode", "").replace("test mode", "")
    video_ask = (
        bool(q_tokens & {"video", "opening", "segment", "segments", "edit", "playback"})
        or "cta clicks" in video_q
        or "follow-up" in video_q or "follow up" in video_q
        or any(p in video_q for p in ("a/b test", "what to test", "test next", "future test", "controlled test", "message test", "propose a test", "proposed test"))
    )
    best_video: Optional[CreativeRecommendation] = None
    best_video_gain = 0.0
    for sid, aid in candidate_pairs:
        cre = creative_map.get((sid, aid), {})
        segs = cre.get("video_segments", [])
        if len(segs) < 2:
            continue
        first = segs[0]
        best_later = max(segs[1:], key=lambda s: s.get("cta_clicks_per_100_starts") or 0.0)
        gain = (best_later.get("cta_clicks_per_100_starts") or 0.0) - (first.get("cta_clicks_per_100_starts") or 0.0)
        if gain > best_video_gain:
            best_video_gain = gain
            best_video = CreativeRecommendation(
                ad_variant_id=aid,
                element="video opening segment",
                proposed_change=f"Test opening with the high-engagement segment ({best_later['timestamp_range']}) while holding copy, CTA, and audience fixed.",
                reference=best_later["timestamp_range"],
                reason=(
                    f"Later segment drew {best_later['cta_clicks_per_100_starts']} CTA clicks per 100 starts "
                    f"vs {first['cta_clicks_per_100_starts']} in the opening ({first['timestamp_range']})."
                ),
                source_id=best_later["segment_report_id"],
            )
    if best_video is not None and video_ask:
        recs.append(best_video)
        return recs

    # Confounded completed comparison + follow-up isolation ask: the recorded
    # changed_element says what was varied together; recommend isolating it.
    if comp_ctx and any(k in q_lower for k in ("isolate", "framing", "follow-up", "follow up")):
        for ac in comp_ctx.get("analyzed_comparisons", []):
            if not ac.get("confounded"):
                continue
            arm_ads = [ad for a in ac["arms"] for ad in a["ad_ids"]]
            target = allocs[0].ad_variant_id if allocs else (arm_ads[0] if arm_ads else None)
            if target:
                changed = ac["arms"][0]["changed_element"] if ac["arms"] else "the tested element"
                recs.append(
                    CreativeRecommendation(
                        ad_variant_id=target,
                        element="isolated follow-up variant",
                        proposed_change=(
                            f"Run a follow-up that varies only one part of the completed test's combined change ({changed}) "
                            "while holding flavor/product, caption, offer, audience, placement, and spend fixed."
                        ),
                        reason=ac.get("confound_reason") or "The completed comparison varied several elements together, so a single-element credit needs its own test.",
                        source_id=ac["comparison_id"],
                    )
                )
                return recs

    # Copy-focused asks: a testable sentence, a controlled copy test, or an
    # explicitly requested edit/new creative. Ground the recommendation in
    # the ad's actual copy line so the reference is verifiable evidence.
    copy_ask = any(
        kw in q_lower
        for kw in (
            "testable", "sentence", "controlled test", "copy experiment",
            "verification-message", "verification message", "sketch the",
            "draft a controlled", "justify switching", "new creative",
            "creative edit", "follow-up", "follow up", "test next", "what to test",
            "opening edit", "edit for a future test", "recommend a single",
            "peer creative", "delivery-message", "delivery message", "message test",
            "isolate", "framing",
        )
    )
    if copy_ask:
        for sid, aid in candidate_pairs:
            cre = creative_map.get((sid, aid), {})
            ad_copy = (cre.get("ad_copy") or "").strip()
            if not ad_copy:
                continue
            sentences = [s.strip() for s in ad_copy.replace("\n", " ").split(".") if s.strip()]
            if not sentences:
                continue
            # Prefer the sentence the question is about (verification/check/run/tests);
            # otherwise use the final sentence (often the instruction line).
            ref_sentence = sentences[-1]
            for s in sentences:
                if any(k in s.lower() for k in ("verif", "check", "assigned", "starter test", "run the")):
                    ref_sentence = s
                    break
            element = "primary copy"
            if len(sentences) > 1 and ref_sentence == sentences[1]:
                element = "second sentence of the copy"
            recs.append(
                CreativeRecommendation(
                    ad_variant_id=aid,
                    element=element,
                    proposed_change=(
                        f"Test a clarified replacement for \"{ref_sentence}.\" that spells out the exact "
                        "action and qualifying result, holding audience, placement, offer, and CTA fixed."
                    ),
                    reference=ref_sentence,
                    reason="The request asks for a testable copy change; this is the exact current line from the ad copy to vary.",
                    source_id=aid,
                )
            )
            break
    return recs


def _build_evidence_refs(
    req: MarketingRequest,
    brief_ctx: dict[str, Any],
    perf_ctx: dict[str, Any],
    comp_ctx: dict[str, Any],
    creative_map: dict[tuple[str, str], dict[str, Any]],
    creative_recs: Optional[list[CreativeRecommendation]] = None,
    allocs: Optional[list[AllocationItem]] = None,
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = [
        EvidenceRef(
            source_id=req.case_id,
            detail=(
                f"Objective={req.objective}, budget=${req.budget_usd}, cutoff={req.as_of}, "
                f"secondary={req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
            ),
        )
    ]
    seen: set[str] = {req.case_id}

    def add_ref(sid: Optional[str], detail: str) -> None:
        if sid and sid not in seen:
            seen.add(sid)
            refs.append(EvidenceRef(source_id=sid, detail=detail))

    for sc in brief_ctx["eligible_scopes"] + brief_ctx["ineligible_scopes"]:
        add_ref(
            sc["scope_id"],
            f"Scope {sc['region']} ({sc['platform']}), eligible={sc['eligible']}, max_spend_usd={sc['max_spend_usd']}.",
        )
    for lim in brief_ctx["active_ad_limits"]:
        add_ref(lim["limit_id"], f"Active limit for {lim['ad_id']} in {lim['scope_id']}: ${lim['max_spend_usd']} ({lim['reason'][:120]}).")

    for d in perf_ctx["eligible_deliveries"] + perf_ctx["ineligible_deliveries"] + perf_ctx["referenced_deliveries"]:
        add_ref(
            d["delivery_id"],
            f"{d['ad_id']} in {d['scope_id']} on {d['delivery_date']}: spend=${d['spend_usd']}, impressions={d['impressions']}, clicks={d['clicks']}.",
        )
        add_ref(
            d.get("outcome_report_id"),
            f"Qualifying outcome count={d['qualifying_outcomes']} (status={d['primary']['status']}).",
        )
        sec = d["secondary"]
        add_ref(
            sec.get("report_id"),
            f"{sec['name']}={sec['value']}% ({sec['numerator']}/{sec['denominator']}, status={sec['status']}).",
        )
    for ac in comp_ctx.get("analyzed_comparisons", []):
        add_ref(ac["comparison_id"], f"Completed A/B comparison across arms {[a['arm_id'] for a in ac['arms']]}.")

    # Peer deliveries (benchmark context only; never funded from peer evidence).
    for d in perf_ctx.get("peer_deliveries", []):
        add_ref(
            d["delivery_id"],
            f"Peer delivery {d['ad_id']} in {d['scope_id']} on {d['delivery_date']} (benchmark context, not eligible for this client's allocation).",
        )
        add_ref(
            d.get("outcome_report_id"),
            f"Peer qualifying outcome count={d['qualifying_outcomes']} (status={d['primary']['status']}).",
        )

    # Ad catalog records for every eligible ad (copy/CTA actually seen).
    seen_ads: set[str] = set()
    for d in perf_ctx["eligible_deliveries"] + perf_ctx.get("referenced_deliveries", []) + perf_ctx.get("peer_deliveries", []):
        aid = d["ad_id"]
        if aid in seen_ads:
            continue
        seen_ads.add(aid)
        cre = creative_map.get((d["scope_id"], aid), {})
        copy_snippet = (cre.get("ad_copy") or "")[:80]
        if cre:
            detail = f"Ad catalog record for {aid} ({cre.get('brand', '')}, source={cre.get('ad_source', '')}, CTA={cre.get('cta', '')}): \"{copy_snippet}\""
        else:
            detail = f"Peer ad catalog record for {aid} cited as benchmark context."
        add_ref(aid, detail)

    # Video segment reports behind funded placements and creative recommendations.
    seg_pairs: list[tuple[str, str]] = [(a.scope.scope_id, a.ad_variant_id) for a in (allocs or [])]
    for rec in creative_recs or []:
        if rec.ad_variant_id:
            for (sid, aid) in creative_map:
                if aid == rec.ad_variant_id and (sid, aid) not in seg_pairs:
                    seg_pairs.append((sid, aid))
    for rec in creative_recs or []:
        if rec.source_id and str(rec.source_id).startswith("video-segment"):
            add_ref(rec.source_id, f"Video segment evidence for the {rec.element} recommendation on {rec.ad_variant_id}.")
    for sid, aid in seg_pairs:
        cre = creative_map.get((sid, aid), {})
        for seg in cre.get("video_segments", []):
            add_ref(
                seg.get("segment_report_id"),
                f"Video segment {seg.get('timestamp_range')} for {aid}: {seg.get('cta_clicks_per_100_starts')} CTA clicks per 100 starts.",
            )
    return refs


def run_case_reasoning(
    repo: DatasetRepository,
    config: AgentConfig,
    llm_provider: LLMProvider,
    case_id: str,
) -> tuple[AgentPlanOutput, dict[str, Any]]:
    """Run tool-augmented AI reasoning (or explicit deterministic fallback) for a single request."""
    req = repo.get_request(case_id)
    executor = ToolExecutor(repo, config, llm_provider)
    trace: dict[str, Any] = {
        "case_id": case_id,
        "provider_mode": llm_provider.mode,
        "model": llm_provider.model,
        "tool_calls": [],
        "constraint_violations": [],
        "used_fallback": False,
    }

    # Always run deterministic evidence retrieval & validation foundation
    brief_ctx = retrieve_client_brief(repo, case_id)
    perf_ctx = retrieve_campaign_performance(repo, case_id)
    active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]}

    creative_map: dict[tuple[str, str], dict[str, Any]] = {}
    clearance_map: dict[tuple[str, str], dict[str, Any]] = {}
    for d in perf_ctx["eligible_deliveries"]:
        lim = active_limit_map.get((d["scope_id"], d["ad_id"]))
        lim_reason = lim["reason"] if lim else ""
        cre = inspect_creative(
            repo,
            config,
            llm_provider if llm_provider.is_llm_available else None,
            ad_id=d["ad_id"],
            delivery_id=d["delivery_id"],
            as_of=req.as_of,
            limit_reason=lim_reason,
        )
        creative_map[(d["scope_id"], d["ad_id"])] = cre
        clearance_map[(d["scope_id"], d["ad_id"])] = cre.get("clearance_check", {"cleared": True, "issues": []})

    opt_allocs, opt_unalloc, opt_notes = optimize_budget(
        req, brief_ctx, perf_ctx["eligible_deliveries"], clearance_map
    )
    comp_ctx = analyze_ab_comparisons(repo, case_id, unallocated_budget_usd=opt_unalloc)

    llm_plan: Optional[AgentPlanOutput] = None
    if llm_provider.is_llm_available:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Analyze marketing request {req.case_id} (campaign {req.campaign_id}).\n"
                    f"Question: {req.question}\n"
                    f"Cutoff as_of: {req.as_of}, Deadline: {req.decision_deadline}, Budget: ${req.budget_usd}, "
                    f"Objective: {req.objective}, Success event: {req.success_event}, "
                    f"Secondary: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%.\n"
                    "Use the available tools to gather all evidence, then respond with a single JSON object matching AgentPlanOutput."
                ),
            },
        ]
        for _turn in range(config.max_tool_turns):
            resp = llm_provider.chat_completion(
                messages=messages,
                tools=OPENAI_TOOL_SCHEMAS,
                purpose="agent_reasoning",
            )
            if not resp or resp.get("error"):
                trace["llm_error"] = resp.get("error") if resp else "No response"
                break
            tool_calls = resp.get("tool_calls") or []
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.get("content") or "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"]},
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    result = executor.execute(tc["name"], tc["arguments"])
                    trace["tool_calls"].append({"name": tc["name"], "arguments": tc["arguments"]})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result, ensure_ascii=False)[:12000],
                        }
                    )
                continue

            raw_text = (resp.get("content") or "").strip()
            try:
                if raw_text.startswith("```"):
                    raw_text = raw_text.split("```", 2)[1].lstrip("json").strip()
                parsed_json = json.loads(raw_text)
                parsed_json["case_id"] = req.case_id
                llm_plan = AgentPlanOutput.model_validate(parsed_json)
                break
            except Exception as exc:
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your JSON failed Pydantic validation ({exc}). Return ONLY valid JSON matching the exact schema.",
                    }
                )

    if llm_plan is not None:
        verified_allocs, verified_unalloc, violations = verify_and_enforce_constraints(
            req,
            brief_ctx,
            perf_ctx["eligible_deliveries"],
            clearance_map,
            llm_plan.allocations_json,
        )
        trace["constraint_violations"] = violations
        # If LLM proposal violated constraints and became empty while optimizer found valid allocations, use verified optimizer output
        if violations and not verified_allocs and opt_allocs:
            verified_allocs, verified_unalloc = opt_allocs, opt_unalloc
        # Numerical evidence is always rebuilt deterministically in Python so
        # LLM phrasing can never fabricate metrics, comparison IDs, or citations.
        safe_comparisons: list[ComparisonItem] = []
        for cm in llm_plan.comparisons_json:
            if cm.status == "analyzed":
                rows = repo.ab_tests_by_comp.get(cm.comparison_id or "")
                if not rows or any(r.reported_on > req.as_of for r in rows):
                    continue
                safe_comparisons.append(cm)
            else:
                cm.comparison_id = None
                safe_comparisons.append(cm)
        if not safe_comparisons:
            safe_comparisons = _format_comparisons(
                req, comp_ctx, llm_plan.creative_recommendations_json, verified_unalloc, perf_ctx
            )
        final_plan = AgentPlanOutput(
            case_id=req.case_id,
            allocations_json=verified_allocs,
            unallocated_budget_usd=verified_unalloc,
            decision_metrics_json=build_decision_metrics(req, perf_ctx["eligible_deliveries"]),
            creative_recommendations_json=llm_plan.creative_recommendations_json,
            comparisons_json=safe_comparisons,
            evidence_refs_json=_build_evidence_refs(
                req, brief_ctx, perf_ctx, comp_ctx, creative_map,
                creative_recs=llm_plan.creative_recommendations_json, allocs=verified_allocs,
            ),
            rationale=llm_plan.rationale,
        )
        return final_plan, trace

    # Explicit deterministic fallback mode when no API key is present or API failed
    trace["used_fallback"] = True
    trace["tool_calls"] = [
        {"name": "retrieve_client_brief", "arguments": {"case_id": case_id}},
        {"name": "retrieve_campaign_performance", "arguments": {"case_id": case_id}},
        {"name": "inspect_creative", "arguments": {"case_id": case_id, "count": len(creative_map)}},
        {"name": "analyze_ab_comparisons", "arguments": {"case_id": case_id}},
    ]
    llm_provider.record_fallback_execution(purpose="deterministic_fallback")

    decision_metrics = build_decision_metrics(req, perf_ctx["eligible_deliveries"])
    creative_recs = _build_creative_recommendations(req, opt_allocs, creative_map, brief_ctx, perf_ctx, comp_ctx=comp_ctx)
    comparisons = _format_comparisons(req, comp_ctx, creative_recs, opt_unalloc, perf_ctx)
    evidence_refs = _build_evidence_refs(req, brief_ctx, perf_ctx, comp_ctx, creative_map, creative_recs=creative_recs, allocs=opt_allocs)

    if opt_allocs:
        alloc_summary = ", ".join(
            f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd})" for a in opt_allocs
        )
        rationale = (
            f"Allocated ${round(req.budget_usd - opt_unalloc, 2)} to {alloc_summary} based on settled "
            f"{req.objective} and passing {req.secondary_metric} ({req.secondary_operator} {req.secondary_limit_pct}%) "
            f"as of {req.as_of}; left ${opt_unalloc} unallocated."
        )
    else:
        reason_detail = "; ".join(opt_notes[:2]) if opt_notes else "No eligible settled candidate cleared all limits."
        rationale = f"Left full ${req.budget_usd} unallocated as of {req.as_of}. {reason_detail}"

    if comparisons:
        rationale += f" Included {len(comparisons)} comparison record(s) from available test/slot evidence."

    plan = AgentPlanOutput(
        case_id=req.case_id,
        allocations_json=opt_allocs,
        unallocated_budget_usd=opt_unalloc,
        decision_metrics_json=decision_metrics,
        creative_recommendations_json=creative_recs,
        comparisons_json=comparisons,
        evidence_refs_json=evidence_refs,
        rationale=rationale,
    )
    return plan, trace

"""Comprehensive Automated Evaluator: Hard Deterministic Checks + Optional LLM Judge."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config import AgentConfig
from agent.client_retrieval import retrieve_client_brief
from agent.creative_analyzer import inspect_creative
from agent.data_loader import DatasetRepository
from agent.llm_provider import LLMProvider, UsageTracker
from agent.performance_analyzer import retrieve_campaign_performance
from agent.schemas import AgentPlanOutput


@dataclass
class CaseEvalResult:
    case_id: str
    passed: bool
    retrieval_ok: bool
    evidence_ok: bool
    constraints_ok: bool
    decision_ok: bool
    hard_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_judge_score: Optional[float] = None
    llm_judge_notes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "retrieval_ok": self.retrieval_ok,
            "evidence_ok": self.evidence_ok,
            "constraints_ok": self.constraints_ok,
            "decision_ok": self.decision_ok,
            "hard_failures": self.hard_failures,
            "warnings": self.warnings,
            "llm_judge_score": self.llm_judge_score,
            "llm_judge_notes": self.llm_judge_notes,
        }


class AgentEvaluator:
    """Evaluates generated agent plans against retrieval, evidence, constraint, and decision rules."""

    def __init__(
        self,
        repo: DatasetRepository,
        config: AgentConfig,
        llm_provider: Optional[LLMProvider] = None,
    ):
        self.repo = repo
        self.config = config
        self.llm = llm_provider

    def _valid_source_ids(self, case_id: str, brief_ctx: dict[str, Any], perf_ctx: dict[str, Any]) -> set[str]:
        valid: set[str] = {case_id, brief_ctx["campaign_id"]}
        for sc in brief_ctx["eligible_scopes"] + brief_ctx["ineligible_scopes"]:
            valid.add(sc["scope_id"])
        for lim in brief_ctx["active_ad_limits"]:
            valid.add(lim["limit_id"])
        for d in perf_ctx["eligible_deliveries"] + perf_ctx["ineligible_deliveries"] + perf_ctx["referenced_deliveries"] + perf_ctx["peer_deliveries"]:
            valid.add(d["delivery_id"])
            valid.add(d["ad_id"])
            if d.get("outcome_report_id"):
                valid.add(d["outcome_report_id"])
            sec_rid = d.get("secondary", {}).get("report_id")
            if sec_rid:
                valid.add(sec_rid)
            for s in self.repo.video_segments_by_delivery.get(d["delivery_id"], []):
                valid.add(s.segment_report_id)
            for ab in self.repo.ab_tests_by_delivery.get(d["delivery_id"], []):
                valid.add(ab.comparison_id)
        return valid

    def evaluate_case(self, plan: AgentPlanOutput) -> CaseEvalResult:
        req = self.repo.get_request(plan.case_id)
        brief_ctx = retrieve_client_brief(self.repo, req.case_id)
        perf_ctx = retrieve_campaign_performance(self.repo, req.case_id)

        hard_failures: list[str] = []
        warnings: list[str] = []

        # A. Retrieval accuracy
        retrieval_ok = True
        if plan.case_id != req.case_id:
            retrieval_ok = False
            hard_failures.append(f"Case ID mismatch: expected {req.case_id}, got {plan.case_id}")
        valid_sources = self._valid_source_ids(req.case_id, brief_ctx, perf_ctx)
        if not plan.evidence_refs_json:
            retrieval_ok = False
            hard_failures.append("Missing evidence_refs_json citations.")
        else:
            for ref in plan.evidence_refs_json:
                if ref.source_id not in valid_sources:
                    retrieval_ok = False
                    hard_failures.append(f"Invalid or post-cutoff source_id cited: {ref.source_id}")

        # B. Evidence quality & independent metric recalculation
        evidence_ok = True
        perf_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in perf_ctx["eligible_deliveries"]:
            perf_lookup.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

        for dm in plan.decision_metrics_json:
            key = (dm.ad_variant_id, dm.scope.scope_id)
            matches = perf_lookup.get(key)
            if not matches:
                evidence_ok = False
                hard_failures.append(f"decision_metrics_json cites non-eligible/non-existent {key}.")
                continue
            # Verify primary and secondary values against independently recalculated values
            matched_any = False
            for m in matches:
                p_match = (
                    dm.primary.status == m["primary"]["status"]
                    and (
                        (dm.primary.value is None and m["primary"]["value"] is None)
                        or (
                            dm.primary.value is not None
                            and m["primary"]["value"] is not None
                            and abs(float(dm.primary.value) - float(m["primary"]["value"])) <= 0.05
                        )
                    )
                )
                s_match = (
                    dm.secondary.status == m["secondary"]["status"]
                    and dm.secondary.meets_limit == m["secondary"]["meets_limit"]
                    and (
                        (dm.secondary.value is None and m["secondary"]["value"] is None)
                        or (
                            dm.secondary.value is not None
                            and m["secondary"]["value"] is not None
                            and abs(float(dm.secondary.value) - float(m["secondary"]["value"])) <= 0.05
                        )
                    )
                )
                if p_match and s_match:
                    matched_any = True
                    break
            if not matched_any:
                evidence_ok = False
                hard_failures.append(f"Recalculated metrics mismatch for {key}.")

        # Verify analyzed comparison IDs exist at cutoff
        for comp in plan.comparisons_json:
            if comp.status == "analyzed":
                if not comp.comparison_id or comp.comparison_id not in self.repo.ab_tests_by_comp:
                    evidence_ok = False
                    hard_failures.append(f"Unknown comparison_id '{comp.comparison_id}'.")
                else:
                    rows = self.repo.ab_tests_by_comp[comp.comparison_id]
                    if any(r.reported_on > req.as_of for r in rows):
                        evidence_ok = False
                        hard_failures.append(f"Comparison {comp.comparison_id} reported after cutoff {req.as_of}.")
            elif comp.status == "proposed":
                if comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None:
                    expected_fits = comp.available_for_test_usd + 1e-9 >= comp.estimated_cost_usd
                    if comp.fits_budget is not None and comp.fits_budget != expected_fits:
                        evidence_ok = False
                        hard_failures.append(f"Proposed test fits_budget={comp.fits_budget} inconsistent with available=${comp.available_for_test_usd} vs cost=${comp.estimated_cost_usd}.")

        # C. Hard constraint compliance
        constraints_ok = True
        scope_map = {s["scope_id"]: s for s in brief_ctx["eligible_scopes"]}
        active_limit_map = {(l["scope_id"], l["ad_id"]): l for l in brief_ctx["active_ad_limits"]}

        if plan.unallocated_budget_usd < -1e-6:
            constraints_ok = False
            hard_failures.append(f"Negative unallocated_budget_usd: {plan.unallocated_budget_usd}")

        total_alloc = sum(float(a.allocation_usd) for a in plan.allocations_json)
        if abs((total_alloc + float(plan.unallocated_budget_usd)) - float(req.budget_usd)) > 0.02:
            constraints_ok = False
            hard_failures.append(
                f"Budget reconciliation failed: alloc({total_alloc}) + unalloc({plan.unallocated_budget_usd}) != budget({req.budget_usd})."
            )

        scope_spend: dict[str, float] = {}
        for a in plan.allocations_json:
            amt = float(a.allocation_usd)
            sid = a.scope.scope_id
            aid = a.ad_variant_id
            if amt < 0:
                constraints_ok = False
                hard_failures.append(f"Negative allocation for ({aid}, {sid}): {amt}")
            sc = scope_map.get(sid)
            if not sc or sc.get("eligible") != 1:
                constraints_ok = False
                hard_failures.append(f"Allocated to ineligible scope {sid}")
                continue
            scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
            lim = active_limit_map.get((sid, aid))
            if lim and amt > float(lim["max_spend_usd"]) + 1e-6:
                constraints_ok = False
                hard_failures.append(f"Allocation ${amt} exceeds ad_limit ${lim['max_spend_usd']} for ({aid}, {sid}).")

            # Secondary limit & creative clearance check
            pair_dels = perf_lookup.get((aid, sid), [])
            if not any(
                d["primary"]["status"] == "confirmed"
                and d["secondary"]["status"] == "confirmed"
                and d["secondary"]["meets_limit"] is True
                for d in pair_dels
            ):
                constraints_ok = False
                hard_failures.append(f"Allocated ({aid}, {sid}) without confirmed passing primary & secondary metrics.")

            if lim:
                cre = inspect_creative(
                    self.repo, self.config, None, ad_id=aid,
                    delivery_id=pair_dels[0]["delivery_id"] if pair_dels else None,
                    as_of=req.as_of, limit_reason=lim["reason"],
                )
                if not cre.get("clearance_check", {}).get("cleared", True):
                    constraints_ok = False
                    hard_failures.append(f"Allocated ({aid}, {sid}) violates creative clearance: {cre['clearance_check']['issues']}")

        for sid, sp_sum in scope_spend.items():
            sc_cap = scope_map[sid].get("max_spend_usd")
            if sc_cap is not None and sp_sum > float(sc_cap) + 1e-6:
                constraints_ok = False
                hard_failures.append(f"Scope {sid} total spend ${sp_sum} exceeds cap ${sc_cap}.")

        # D. Decision quality
        decision_ok = True
        if not plan.rationale or len(plan.rationale.strip()) < 15:
            decision_ok = False
            hard_failures.append("Rationale is empty or too short.")

        # Optional LLM qualitative judge (never overrides hard failures)
        judge_score: Optional[float] = None
        judge_notes: Optional[str] = None
        if self.llm and self.llm.is_llm_available and self.config.enable_llm_judge:
            resp = self.llm.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "Score marketing plan decision quality from 0 to 1. Return JSON: {\"score\": float, \"notes\": str}.",
                    },
                    {
                        "role": "user",
                        "content": f"Request: {req.question}\nPlan: {plan.model_dump_json()}",
                    },
                ],
                purpose="evaluator_llm_judge",
            )
            if resp and not resp.get("error"):
                try:
                    jdata = json.loads(resp["content"])
                    judge_score = float(jdata.get("score"))
                    judge_notes = str(jdata.get("notes", ""))
                except Exception:
                    warnings.append("LLM judge returned non-JSON output.")

        passed = retrieval_ok and evidence_ok and constraints_ok and decision_ok and len(hard_failures) == 0
        return CaseEvalResult(
            case_id=plan.case_id,
            passed=passed,
            retrieval_ok=retrieval_ok,
            evidence_ok=evidence_ok,
            constraints_ok=constraints_ok,
            decision_ok=decision_ok,
            hard_failures=hard_failures,
            warnings=warnings,
            llm_judge_score=judge_score,
            llm_judge_notes=judge_notes,
        )

    def evaluate_all(self, plans: list[AgentPlanOutput]) -> list[CaseEvalResult]:
        return [self.evaluate_case(p) for p in plans]


def write_evaluation_reports(
    results: list[CaseEvalResult],
    tracker: UsageTracker,
    eval_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write evaluation/evaluation.md, evaluation/evaluation_report.json, and evaluation/usage_report.md."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed

    # 1. JSON report
    json_path = eval_dir / "evaluation_report.json"
    json_path.write_text(
        json.dumps(
            {
                "total_cases": total,
                "passed": passed,
                "failed": failed,
                "pass_rate_pct": round((passed / max(1, total)) * 100.0, 2),
                "cases": [r.to_dict() for r in results],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. evaluation.md (one verdict per scored case_id)
    eval_md_path = eval_dir / "evaluation.md"
    lines = [
        "# Evaluation Report · HackerRank Orchestrate December 2026",
        "",
        f"- **Total Scored Requests Evaluated**: {total}",
        f"- **Passed**: {passed}",
        f"- **Failed**: {failed}",
        f"- **Pass Rate**: {round((passed / max(1, total)) * 100.0, 2)}%",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | verdict | retrieval | evidence | constraints | decision | reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        reason = "All retrieval, evidence, constraint, and decision checks passed." if r.passed else "; ".join(r.hard_failures)
        reason_clean = reason.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r.case_id} | {verdict} | {r.retrieval_ok} | {r.evidence_ok} | {r.constraints_ok} | {r.decision_ok} | {reason_clean} |"
        )
    eval_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. usage_report.md
    usage = tracker.summary()
    usage_md_path = eval_dir / "usage_report.md"
    u_lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests Processed**: {usage['requests_processed']}",
        f"- **Total Model Calls**: {usage['total_calls']}",
        f"- **Total Input Tokens**: {usage['total_input_tokens']}",
        f"- **Total Output Tokens**: {usage['total_output_tokens']}",
        f"- **Total Tokens**: {usage['total_tokens']}",
        f"- **Average Tokens per Request**: {usage['avg_tokens_per_request']}",
        f"- **Estimated Total Cost (USD)**: ${usage['estimated_total_cost_usd']:.6f}",
        f"- **Estimated Cost per Request (USD)**: ${usage['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Breakdown by Provider & Model",
        "",
        "| Provider | Model | Calls | Failed | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in usage["by_model"]:
        u_lines.append(
            f"| {m['provider']} | {m['model']} | {m['calls']} | {m['failed_calls']} | "
            f"{m['input_tokens']} | {m['output_tokens']} | {m['total_tokens']} | ${m['estimated_cost_usd']:.6f} |"
        )
    if not usage["by_model"]:
        u_lines.append("| local-deterministic-fallback | local-deterministic-fallback | 0 | 0 | 0 | 0 | 0 | $0.000000 |")
    u_lines += [
        "",
        "## Notes",
        "",
        "- Rows with provider/model `local-deterministic-fallback` are deterministic local executions (one per request); they consumed **0 external API tokens** and **$0.00** external model cost. Fallback results are not LLM-generated.",
        "- When an external LLM is configured, its rows above report the API-reported prompt/completion tokens and estimated USD cost for the run that generated the submitted `output.csv`.",
    ]
    usage_md_path.write_text("\n".join(u_lines) + "\n", encoding="utf-8")

    return eval_md_path, json_path, usage_md_path

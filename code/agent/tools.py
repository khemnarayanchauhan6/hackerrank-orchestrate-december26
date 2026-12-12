"""Callable tool registry and OpenAI tool-calling schemas for the agent."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from config import AgentConfig
from agent.client_retrieval import retrieve_client_brief
from agent.comparison_engine import analyze_ab_comparisons
from agent.creative_analyzer import inspect_creative
from agent.data_loader import DatasetRepository
from agent.llm_provider import LLMProvider
from agent.performance_analyzer import retrieve_campaign_performance


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_client_brief",
            "description": (
                "Retrieve the client brief, budget, primary objective, protected secondary metric and limit, "
                "eligible/ineligible scopes, and active ad limits as of the case cutoff date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "The case_id from marketing_requests.csv"}
                },
                "required": ["case_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_campaign_performance",
            "description": (
                "Retrieve campaign delivery metrics, authoritative qualifying outcomes, secondary metric rates, "
                "CTR/CPC/CPM/CVR/CPA/net_value, and pending/incomplete flags as of the case cutoff date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "scope_id": {"type": "string", "description": "Optional scope_id filter"},
                    "ad_id": {"type": "string", "description": "Optional ad_id filter"},
                },
                "required": ["case_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative",
            "description": (
                "Inspect ad copy, CTA, image/carousel/video metadata, visual CV/vision features, "
                "and video segment engagement metrics, plus creative clearance checks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "delivery_id": {"type": "string", "description": "Optional delivery_id for video segment inspection"},
                    "as_of": {"type": "string", "description": "Cutoff date YYYY-MM-DD"},
                    "limit_reason": {"type": "string", "description": "Optional creative clearance requirement text"},
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_ab_comparisons",
            "description": (
                "Analyze completed A/B comparisons linked to the case's deliveries (checking arm pooling validity "
                "and confounding), and compute feasibility (cost, budget, sample capacity, deadline) for proposed tests."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "unallocated_budget_usd": {
                        "type": "number",
                        "description": "Optional remaining budget after planned rollout allocations",
                    },
                },
                "required": ["case_id"],
            },
        },
    },
]


class ToolExecutor:
    """Dispatches agent tool calls against the indexed DatasetRepository."""

    def __init__(
        self,
        repo: DatasetRepository,
        config: AgentConfig,
        llm_provider: Optional[LLMProvider] = None,
    ):
        self.repo = repo
        self.config = config
        self.llm_provider = llm_provider
        self._registry: dict[str, Callable[..., dict[str, Any]]] = {
            "retrieve_client_brief": self._tool_brief,
            "retrieve_campaign_performance": self._tool_performance,
            "inspect_creative": self._tool_creative,
            "analyze_ab_comparisons": self._tool_comparisons,
        }

    def _tool_brief(self, case_id: str) -> dict[str, Any]:
        return retrieve_client_brief(self.repo, case_id)

    def _tool_performance(
        self,
        case_id: str,
        scope_id: Optional[str] = None,
        ad_id: Optional[str] = None,
    ) -> dict[str, Any]:
        return retrieve_campaign_performance(
            self.repo, case_id=case_id, scope_id=scope_id, ad_id=ad_id
        )

    def _tool_creative(
        self,
        ad_id: str,
        delivery_id: Optional[str] = None,
        as_of: Optional[str] = None,
        limit_reason: str = "",
    ) -> dict[str, Any]:
        return inspect_creative(
            self.repo,
            self.config,
            self.llm_provider,
            ad_id=ad_id,
            delivery_id=delivery_id,
            as_of=as_of,
            limit_reason=limit_reason,
        )

    def _tool_comparisons(
        self,
        case_id: str,
        unallocated_budget_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        return analyze_ab_comparisons(
            self.repo, case_id=case_id, unallocated_budget_usd=unallocated_budget_usd
        )

    def execute(self, name: str, arguments_json: str | dict[str, Any]) -> dict[str, Any]:
        if name not in self._registry:
            return {"error": f"Unknown tool '{name}'"}
        try:
            args = (
                json.loads(arguments_json)
                if isinstance(arguments_json, str)
                else dict(arguments_json)
            )
            return self._registry[name](**args)
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {exc}"}

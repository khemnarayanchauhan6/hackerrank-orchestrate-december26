"""Configurable LLM provider interface with retry, token/cost tracking, and offline fallback."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI

from config import AgentConfig, DEFAULT_MODEL_PRICING
from agent.schemas import LLMCallRecord


@dataclass
class UsageTracker:
    """Tracks model calls, token counts, and estimated USD cost across a run."""

    records: list[LLMCallRecord] = field(default_factory=list)
    total_requests_processed: int = 0

    def add(self, rec: LLMCallRecord) -> None:
        self.records.append(rec)

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        pricing = DEFAULT_MODEL_PRICING.get(model)
        if not pricing:
            return 0.0
        return (input_tokens / 1_000_000.0) * pricing.input_per_1m + (
            output_tokens / 1_000_000.0
        ) * pricing.output_per_1m

    def summary(self) -> dict[str, Any]:
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        for r in self.records:
            key = (r.provider, r.model)
            bucket = by_model.setdefault(
                key,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "failed_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            if not r.success:
                bucket["failed_calls"] += 1
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.input_tokens + r.output_tokens
            bucket["estimated_cost_usd"] += r.estimated_cost_usd

        total_in = sum(r.input_tokens for r in self.records)
        total_out = sum(r.output_tokens for r in self.records)
        total_cost = sum(r.estimated_cost_usd for r in self.records)
        denom = max(1, self.total_requests_processed)
        return {
            "requests_processed": self.total_requests_processed,
            "total_calls": len(self.records),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "avg_tokens_per_request": round((total_in + total_out) / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": list(by_model.values()),
        }


class LLMProvider:
    """Unified provider supporting OpenAI-compatible APIs, Gemini, and offline fallback."""

    def __init__(self, config: AgentConfig, tracker: Optional[UsageTracker] = None):
        self.config = config
        self.tracker = tracker or UsageTracker()
        self.mode = config.resolved_provider_mode()
        self.model = config.active_model_name()
        self.vision_model = config.vision_model if self.mode == "openai-compatible" else self.model
        self._client: Optional[OpenAI] = self._build_client()

    def _build_client(self) -> Optional[OpenAI]:
        if self.mode == "openai-compatible":
            kwargs: dict[str, Any] = {
                "api_key": self.config.openai_api_key,
                "timeout": self.config.request_timeout_sec,
            }
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            return OpenAI(**kwargs)
        if self.mode == "gemini-openai-compatible":
            return OpenAI(
                api_key=self.config.gemini_api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                timeout=self.config.request_timeout_sec,
            )
        return None

    @property
    def is_llm_available(self) -> bool:
        return self._client is not None

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
        purpose: str = "agent_reasoning",
        model_override: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Execute a chat completion with retries; returns None in offline fallback mode or on hard failure."""
        if not self._client:
            return None

        target_model = model_override or self.model
        last_err = ""
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                if response_format:
                    kwargs["response_format"] = response_format

                resp = self._client.chat.completions.create(**kwargs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = self.tracker.estimate_cost(target_model, in_tok, out_tok)
                self.tracker.add(
                    LLMCallRecord(
                        provider=self.mode,
                        model=target_model,
                        purpose=purpose,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        estimated_cost_usd=cost,
                        latency_ms=dt_ms,
                        success=True,
                    )
                )
                msg = resp.choices[0].message
                tool_calls = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        tool_calls.append(
                            {
                                "id": tc.id,
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        )
                return {
                    "content": msg.content or "",
                    "tool_calls": tool_calls,
                    "raw_message": msg,
                }
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = str(exc)
                self.tracker.add(
                    LLMCallRecord(
                        provider=self.mode,
                        model=target_model,
                        purpose=purpose,
                        latency_ms=dt_ms,
                        success=False,
                        error=last_err,
                    )
                )
                if attempt < self.config.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
        return {"error": last_err, "content": "", "tool_calls": []}

    def inspect_images_vision(
        self,
        prompt: str,
        image_paths: list[Path],
        purpose: str = "creative_vision",
    ) -> Optional[str]:
        """Inspect one or more images using a vision-capable model when configured."""
        if not self._client or not self.config.enable_vision_llm or not image_paths:
            return None

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths[:4]:
            if not p.exists():
                continue
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            ext = p.suffix.lower().lstrip(".") or "jpeg"
            mime = "image/png" if ext == "png" else "image/jpeg"
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "low"},
                }
            )
        if len(content) == 1:
            return None

        res = self.chat_completion(
            messages=[{"role": "user", "content": content}],
            purpose=purpose,
            model_override=self.vision_model,
        )
        if not res or res.get("error"):
            return None
        return res.get("content") or None

    def record_fallback_execution(self, purpose: str = "deterministic_fallback") -> None:
        """Explicitly log a zero-API-token fallback execution without pretending LLM usage."""
        self.tracker.add(
            LLMCallRecord(
                provider="local-deterministic-fallback",
                model="local-deterministic-fallback",
                purpose=purpose,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=0.0,
                success=True,
            )
        )

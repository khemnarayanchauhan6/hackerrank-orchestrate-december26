"""Runtime configuration and path resolution for the Marketing Budget Optimization Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
load_dotenv(CODE_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for supported models (approximate public rates)."""

    input_per_1m: float
    output_per_1m: float


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing(2.50, 10.00),
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4.1": ModelPricing(2.00, 8.00),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00),
    "local-deterministic-fallback": ModelPricing(0.0, 0.0),
}


@dataclass
class AgentConfig:
    """Central configuration for dataset paths, LLM provider, and execution limits."""

    repo_root: Path = field(default_factory=lambda: REPO_ROOT)
    code_dir: Path = field(default_factory=lambda: CODE_DIR)
    dataset_dir: Path = field(default_factory=lambda: REPO_ROOT / "dataset")
    output_csv_path: Path = field(default_factory=lambda: REPO_ROOT / "output.csv")
    requests_csv: Path = field(default_factory=lambda: REPO_ROOT / "dataset" / "marketing_requests.csv")
    sample_requests_csv: Path = field(default_factory=lambda: REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
    sample_output_csv: Path = field(default_factory=lambda: REPO_ROOT / "dataset" / "sample_output.csv")
    evaluation_dir: Path = field(default_factory=lambda: CODE_DIR / "evaluation")
    traces_dir: Path = field(default_factory=lambda: CODE_DIR / "evaluation" / "traces")
    logs_dir: Path = field(default_factory=lambda: CODE_DIR / "logs")

    # LLM / Provider configuration
    provider: str = field(default_factory=lambda: os.getenv("AGENT_PROVIDER", "auto"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini")))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

    request_timeout_sec: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SEC", "45")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))
    max_tool_turns: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOOL_TURNS", "8")))
    enable_llm_judge: bool = field(default_factory=lambda: os.getenv("ENABLE_LLM_JUDGE", "true").lower() == "true")
    enable_vision_llm: bool = field(default_factory=lambda: os.getenv("ENABLE_VISION_LLM", "true").lower() == "true")
    small_sample_threshold: int = 10

    def resolved_provider_mode(self) -> str:
        """Return active provider mode without fabricating an API connection."""
        if self.provider == "fallback":
            return "local-deterministic-fallback"
        if self.openai_api_key:
            return "openai-compatible"
        if self.gemini_api_key:
            return "gemini-openai-compatible"
        return "local-deterministic-fallback"

    def active_model_name(self) -> str:
        mode = self.resolved_provider_mode()
        if mode == "openai-compatible":
            return self.openai_model
        if mode == "gemini-openai-compatible":
            return self.gemini_model
        return "local-deterministic-fallback"

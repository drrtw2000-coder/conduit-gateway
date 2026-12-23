from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class HttpSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=1338, ge=1, le=65535)
    request_timeout_s: float = Field(default=60.0, gt=0.0)
    max_body_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    graceful_shutdown_s: float = Field(default=20.0, gt=0.0)
    cors_origins: str = ""
    cors_allow_all: bool = False  # SECURE DEFAULT: closed unless explicitly enabled
    cors_max_age_s: int = 600
    # P8/P2: CPU thread pool (tokenization, hashing, serialization).
    # Mostly GIL-bound short tasks — 16 saturates; 128 threads only add
    # scheduler noise in latency-sensitive code.
    cpu_pool_workers: int = Field(default=16, ge=1, le=64)


class StorageSettings(BaseModel):
    data_dir: Path = Path("data")
    config_dir: Path = Path("config")

    @property
    def event_log_path(self) -> Path:
        return self.data_dir / "events.log"

    @property
    def conversations_db(self) -> Path:
        return self.data_dir / "conversations.db"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def overrides_dir(self) -> Path:
        return self.data_dir / "overrides"


class WorkloadWeights(BaseModel):
    quality: float = 1.0
    speed: float = 0.5
    reliability: float = 1.0
    cost: float = 0.5
    availability: float = 0.3
    freshness: float = 0.2
    prompt_cache: float = 0.5
    session_affinity: float = 0.3
    exploration: float = 0.1
    priority: float = 0.3
    freshness_grace_s: float = 60.0  # seconds before decay starts
    freshness_decay_s: float = 840.0  # seconds for full decay to -1.0


class WorkloadSettings(BaseModel):
    chat: WorkloadWeights = Field(default_factory=WorkloadWeights)
    code: WorkloadWeights = Field(default_factory=WorkloadWeights)
    extract: WorkloadWeights = Field(default_factory=WorkloadWeights)
    essay: WorkloadWeights = Field(default_factory=WorkloadWeights)
    agent: WorkloadWeights = Field(default_factory=WorkloadWeights)
    bulk: WorkloadWeights = Field(default_factory=WorkloadWeights)
    probe: WorkloadWeights = Field(default_factory=WorkloadWeights)

    # CRITICAL: Explicit weight profiles for intent-driven virtual models.
    # These override the text classifier and enforce strict SLA routing.
    max: WorkloadWeights = Field(
        default_factory=lambda: WorkloadWeights(
            quality=1.0,  # Strictly optimize for iq_observed and success_posterior
            speed=0.0,  # Completely ignore latency
            reliability=1.0,  # Must not route to flaky providers
            cost=0.0,  # Completely ignore cost
            availability=0.3,  # Mild consideration so it doesn't deadlock on rate limits
            freshness=0.0,  # Ignore model release date
            prompt_cache=0.0,  # Ignore cache hit probability
            session_affinity=0.0,  # Always hunt for the highest IQ globally
            exploration=0.05,  # CRITICAL: Must retain 5% exploration to discover new high-IQ models
            priority=1.0,  # High priority in the execution queue
        )
    )
    turbo: WorkloadWeights = Field(
        default_factory=lambda: WorkloadWeights(
            quality=0.2,  # Low, but non-zero to avoid total garbage responses
            speed=1.0,  # Strictly optimize for latency_ewma_s and ttft
            reliability=1.0,  # Must not route to flaky providers
            cost=0.3,  # Minor consideration (fast models are usually cheap anyway)
            availability=0.8,  # High consideration: a rate-limited fast model is useless
            freshness=0.0,
            prompt_cache=0.0,
            session_affinity=0.0,
            exploration=0.05,  # CRITICAL: Must retain 5% exploration to discover new fast models
            priority=0.8,
        )
    )

    agent: WorkloadWeights = Field(
        default_factory=lambda: WorkloadWeights(
            freshness_grace_s=30.0,  # shorter grace for agent
            freshness_decay_s=300.0,  # 5 min decay window
        )
    )
    bulk: WorkloadWeights = Field(
        default_factory=lambda: WorkloadWeights(
            freshness_grace_s=120.0,  # longer grace for bulk
            freshness_decay_s=1800.0,  # 30 min decay window
        )
    )
    probe: WorkloadWeights = Field(
        default_factory=lambda: WorkloadWeights(
            freshness=0.0,  # freshness irrelevant for probes
        )
    )


class RoutingSettings(BaseModel):
    pool_size: int = Field(default=8, ge=1, le=32)
    fast_path_size: int = Field(default=10_000, ge=0)
    deadline_default_s: float = Field(default=60.0, gt=0.0)
    context_safety_factor: float = Field(default=1.15, ge=1.0, le=2.0)
    exploration_rate: float = Field(default=0.05, ge=0.0, le=1.0)


class HedgeSettings(BaseModel):
    enabled: bool = True
    ttft_multiplier: float = Field(default=2.0, gt=0.0)
    ttft_max_s: float = Field(default=5.0, gt=0.0)
    waste_ratio_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    waste_window_min: int = Field(default=20, ge=1)
    # P8/H1: cost ceiling for hedging. When the primary candidate's estimated
    # cost (nominal 1024 output tokens) exceeds this, the executor downgrades
    # to solo — hedging doubles upstream spend, so expensive routes must not
    # be hedged by default. 0.0 disables the cap (hedge whenever enabled).
    max_hedge_cost_usd: float = Field(default=0.002, ge=0.0)
    # Comma-separated WorkloadClass values that never hedge (correlated
    # bulk traffic gains nothing from racing two arms).
    hedge_blocked_workloads: str = "bulk"


class LearningSettings(BaseModel):
    enabled: bool = False
    eval_interval_s: float = Field(default=6 * 3600.0, gt=0.0)
    eval_budget_ratio: float = Field(default=0.02, ge=0.0, le=0.5)
    eval_budget_ceiling_usd: float | None = None
    eval_prompts_path: Path = Path("config/evals/prompts.yaml")
    eval_prompts_per_route: int = 3
    eval_pace_s: float = 1.0
    eval_max_sweep_s: float = 1800.0
    weight_calibration: Literal["off", "weekly", "daily"] = "weekly"
    shadow_traffic_ratio: float = Field(default=0.01, ge=0.0, le=0.1)
    judge_route_hint: str | None = None
    cap_restore_enabled: bool = False
    cap_restore_base_backoff_s: float = 3600.0
    cap_restore_max_backoff_s: float = 7 * 24 * 3600.0
    cap_restore_jitter_ratio: float = 0.10


class AdminSettings(BaseModel):
    token: str = ""
    require_token: bool = True

    @field_validator("token")
    @classmethod
    def token_strength(cls, v: str) -> str:
        if v and len(v) < 24:
            raise ValueError("admin token must be >= 24 chars")
        return v


class TelemetrySettings(BaseModel):
    otel_enabled: bool = False
    otel_endpoint: str = ""
    prometheus_enabled: bool = True
    structured_logs: bool = True
    audit_log: bool = True
    replay_capacity: int = Field(default=10_000, ge=1)
    replay_flush_path: Path = Path("data/replay.jsonl")
    replay_flush_interval_s: float = Field(default=5.0, gt=0.0)
    dashboard_tick_hz: float = Field(default=2.0, gt=0.0)
    # C4+M11: cap snapshot rebuild rate (50ms == 20Hz) to prevent GC thrash
    # under load. 0.0 disables throttling. Wired into StateBus by wire.py.
    snapshot_min_interval_s: float = Field(default=0.05, ge=0.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CONDUIT__",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    http: HttpSettings = Field(default_factory=HttpSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    hedging: HedgeSettings = Field(default_factory=HedgeSettings)
    workloads: WorkloadSettings = Field(default_factory=WorkloadSettings)
    learning: LearningSettings = Field(default_factory=LearningSettings)
    admin: AdminSettings = Field(default_factory=AdminSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)

    @classmethod
    def load(cls, config_path: Path | None = None) -> "Settings":
        import os

        # NOTE: This manual .env -> os.environ hydration is intentional and NOT
        # redundant with pydantic's env_file. ProvidersConfig.load reads provider
        # API keys directly from os.environ (env_keys in providers.yaml); those keys
        # never pass through Settings, so they must be present in the process env.
        env_path = Path(".env")
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

        cfg_path = config_path or Path("config/conduit.yaml")
        overlay: dict[str, object] = {}
        if cfg_path.exists():
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise ValueError("config root must be a mapping")
            overlay = loaded
        return cls.model_validate(overlay)

"""Typed configuration schema for the orchestra runtime."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class HostProfile(StrEnum):
    """Supported IDE/CLI profiles."""

    cursor = "cursor"
    claude = "claude"
    codex = "codex"
    gemini = "gemini"


class RetryConfig(BaseModel):
    """Retry and timeout controls for external calls."""

    model_config = ConfigDict(extra="forbid")

    retries: int = Field(default=2, ge=0, le=10)
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=120.0)


class PenpotMcpConfig(BaseModel):
    """Managed stdio process configuration for Penpot MCP."""

    model_config = ConfigDict(extra="forbid")

    mode: str = Field(default="stdio")
    command: str = Field(default="penpot-mcp")
    args: list[str] = Field(default_factory=list)
    url: str = Field(default="")

    @model_validator(mode="after")
    def validate_mode_settings(self) -> PenpotMcpConfig:
        """Validate command requirements by selected runtime mode."""
        if self.mode not in {"stdio", "host", "remote"}:
            raise ValueError("penpot_mcp.mode must be one of: 'stdio', 'host', 'remote'")
        if self.mode == "stdio" and not self.command.strip():
            raise ValueError("penpot_mcp.command is required when mode='stdio'")
        if self.mode == "remote" and not self.url.strip():
            raise ValueError("penpot_mcp.url is required when mode='remote'")
        return self


class WriteMode(StrEnum):
    """Policy mode for write-capable Penpot tools."""

    read_only = "read_only"
    allow = "allow"


class PolicyConfig(BaseModel):
    """Runtime policy controls for tool safety and execution limits."""

    model_config = ConfigDict(extra="forbid")

    write_mode: WriteMode = WriteMode.read_only
    max_tool_calls_per_turn: int = Field(default=6, ge=1, le=20)


class ModelConfig(BaseModel):
    """Text and image model routing configuration."""

    model_config = ConfigDict(extra="forbid")

    text_model: str = Field(min_length=1)
    image_model: str = Field(min_length=1)
    provider: str = Field(default="host-native", min_length=1)


class AgentRoleConfig(StrEnum):
    """Logical role used by the orchestrator handoff policy."""

    director = "director"
    planner = "planner"
    implementer = "implementer"
    reviewer = "reviewer"
    general = "general"


class AgentCliBackendConfig(StrEnum):
    """External agent backend selection."""

    deterministic = "deterministic"
    cursor = "cursor"
    codex = "codex"


class RoutingStrategy(StrEnum):
    """Backend routing strategy."""

    priority_first = "priority-first"
    capability_first = "capability-first"


class AgentBackendConfig(BaseModel):
    """ACP-style backend routing configuration."""

    model_config = ConfigDict(extra="forbid")

    primary: str = Field(default="cursor", min_length=1)
    fallbacks: list[str] = Field(default_factory=lambda: ["codex"])
    strategy: RoutingStrategy = RoutingStrategy.priority_first
    allow_deterministic_fallback: bool = True
    external_agent_timeout_seconds: float = Field(
        default=300.0,
        gt=0.0,
        le=3600.0,
        description="Subprocess timeout for CLI-backed agents (cursor-agent, codex).",
    )

    @field_validator("fallbacks")
    @classmethod
    def normalize_fallbacks(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                continue
            if stripped not in normalized:
                normalized.append(stripped)
        return normalized


class RagRetrievalMode(StrEnum):
    """How HybridRetriever combines lexical, BM25, and dense signals."""

    lexical_only = "lexical_only"
    bm25 = "bm25"
    dense = "dense"
    hybrid = "hybrid"


class MissionStepTemplate(BaseModel):
    """Default checklist row when starting a mission without explicit steps."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    owner_agent_hint: str = ""


class MissionConfig(BaseModel):
    """Mission orchestration (checklist, injection, footer sync, auto driver)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    inject_into_queries: bool = True
    parse_assistant_footer: bool = True
    default_step_templates: list[MissionStepTemplate] = Field(
        default_factory=lambda: [
            MissionStepTemplate(
                id="plan",
                title="Plan",
                description="Plan the work",
            ),
            MissionStepTemplate(
                id="implement",
                title="Implement",
                description="Execute changes in Penpot",
            ),
            MissionStepTemplate(
                id="verify",
                title="Verify",
                description="Verify outcomes against criteria",
            ),
            MissionStepTemplate(
                id="signoff",
                title="Sign-off",
                description="Close the mission",
            ),
        ],
    )
    max_auto_iterations: int = Field(default=0, ge=0, le=100)
    auto_loop_seed_prompt: str = Field(
        default="Continue the active mission: advance or complete the next pending step.",
        min_length=1,
    )
    require_all_steps_done: bool = True
    max_incomplete_steps_shown: int = Field(default=3, ge=1, le=20)


class RagConfig(BaseModel):
    """Knowledge base paths and retrieval strategy."""

    model_config = ConfigDict(extra="forbid")

    kb_root: str = Field(default="kb", min_length=1)
    retrieval: RagRetrievalMode = RagRetrievalMode.lexical_only
    chunk_size: int = Field(default=1200, ge=200, le=16000)
    chunk_overlap: int = Field(default=180, ge=0, le=4000)
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        min_length=1,
        description="fastembed model id for dense / hybrid retrieval.",
    )
    rrf_k: int = Field(default=60, ge=1, le=500)
    vision_caption_prompt: str = Field(
        default=(
            "Describe this image for a design system knowledge base: "
            "layout, colors, typography, components."
        ),
        min_length=1,
    )
    allow_kb_writes: bool = False
    kb_write_namespaces: list[str] = Field(
        default_factory=lambda: ["project-context"],
        description="Namespaces agents may append to via project_kb_record.",
    )
    kb_write_max_chunks_per_call: int = Field(default=32, ge=1, le=200)
    kb_write_max_chars_per_chunk: int = Field(default=32_000, ge=256, le=500_000)
    kb_write_max_total_chars: int = Field(default=200_000, ge=1024, le=2_000_000)
    penpot_learn_agent_id: str = Field(
        default="",
        description=(
            "When set, /learn-penpot runs as this agent id (must exist in agents) instead of "
            "the director for that turn."
        ),
    )
    penpot_learn_validate_agent_id: str = Field(
        default="",
        description=(
            "When set, /validate-penpot-learn runs as this agent id for that turn."
        ),
    )

    @field_validator("kb_write_namespaces")
    @classmethod
    def normalize_kb_write_namespaces(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for raw in value:
            s = raw.strip()
            if not s or s in seen:
                continue
            seen.append(s)
        return seen

    @model_validator(mode="after")
    def validate_chunk_window(self) -> RagConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("rag.chunk_overlap must be smaller than rag.chunk_size")
        if self.allow_kb_writes and not self.kb_write_namespaces:
            raise ValueError(
                "rag.kb_write_namespaces must be non-empty when allow_kb_writes is true"
            )
        return self


class AgentConfig(BaseModel):
    """Definition of an individual runtime agent."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    allowed_tools: list[str] = Field(default_factory=list)
    can_delegate: bool = True
    role: AgentRoleConfig = AgentRoleConfig.general

    @field_validator("allowed_tools")
    @classmethod
    def no_blank_tools(cls, value: list[str]) -> list[str]:
        """Remove duplicate tools and reject blanks."""
        normalized: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("allowed_tools cannot contain blank values")
            if stripped not in normalized:
                normalized.append(stripped)
        return normalized


class AppConfig(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(extra="forbid")

    host_profile: HostProfile
    models: ModelConfig
    penpot_mcp: PenpotMcpConfig = Field(default_factory=PenpotMcpConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    agent_cli_backend: AgentCliBackendConfig = AgentCliBackendConfig.deterministic
    agent_backend: AgentBackendConfig = Field(default_factory=AgentBackendConfig)
    acp_enabled: bool = True
    agents: list[AgentConfig] = Field(min_length=1)
    director_agent_id: str = Field(min_length=1)
    orchestrate_via_director: bool = Field(
        default=False,
        description=(
            "When true, each user turn runs the director agent first (even if the session "
            "active agent was handed off). The director can delegate to specialists via "
            "deterministic delegation; planner/implementer/reviewer pipeline is skipped."
        ),
    )
    rag: RagConfig = Field(default_factory=RagConfig)
    mission: MissionConfig = Field(default_factory=MissionConfig)

    @model_validator(mode="after")
    def validate_agents(self) -> AppConfig:
        """Ensure unique IDs and valid director selection."""
        ids = [agent.id for agent in self.agents]
        if len(ids) != len(set(ids)):
            raise ValueError("agent IDs must be unique")
        if self.director_agent_id not in ids:
            raise ValueError("director_agent_id must match one agent id")
        return self


def _expand_builtin_kb_prompts(cfg: AppConfig) -> AppConfig:
    """Replace marker system_prompt values with full builtin learner/validator text."""
    from .kb_builtin_prompts import (
        BUILTIN_LEARNER_MARKER,
        BUILTIN_VALIDATOR_MARKER,
        PENPOT_KB_LEARNER_SYSTEM,
        PENPOT_KB_VALIDATOR_SYSTEM,
    )

    changed = False
    agents: list[AgentConfig] = []
    for agent in cfg.agents:
        sp = agent.system_prompt.strip()
        if sp == BUILTIN_LEARNER_MARKER:
            agents.append(agent.model_copy(update={"system_prompt": PENPOT_KB_LEARNER_SYSTEM}))
            changed = True
        elif sp == BUILTIN_VALIDATOR_MARKER:
            agents.append(
                agent.model_copy(update={"system_prompt": PENPOT_KB_VALIDATOR_SYSTEM}),
            )
            changed = True
        else:
            agents.append(agent)
    if not changed:
        return cfg
    return cfg.model_copy(update={"agents": agents})


def load_config_from_dict(raw: dict) -> AppConfig:
    """Validate and load config from a plain dictionary."""
    cfg = AppConfig.model_validate(raw)
    return _expand_builtin_kb_prompts(cfg)

"""Pydantic request and response schemas for the WikiMind API.

Defines the data contracts for the FastAPI endpoints, ensuring strict
validation of incoming requests and consistent serialization of outgoing
responses. All schemas use Pydantic V2 model conventions.
"""

from typing import Optional

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class QueryStrategies(BaseModel):
    """User-configurable retrieval strategy toggles.

    Each boolean flag controls whether a specific query expansion or
    retrieval strategy is active for the current request.
    """

    multi_query: bool = Field(
        default=False,
        description="Generate 3 semantically diverse query reformulations.",
    )
    hyde: bool = Field(
        default=False,
        description="Generate a hypothetical answer and use its embedding for retrieval.",
    )
    step_back: bool = Field(
        default=False,
        description="Generate an abstract foundational query for broader context.",
    )
    decomposition: bool = Field(
        default=False,
        description="Break multi-part questions into atomic sub-questions.",
    )
    page_index: bool = Field(
        default=False,
        description="Enable vectorless PageIndex tree navigation for deep extraction.",
    )
    knowledge_graph: bool = Field(
        default=False,
        description="Enable knowledge graph traversal for multi-hop entity queries.",
    )


class ChatRequest(BaseModel):
    """Request body for the ``POST /chat`` endpoint."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's natural language query.",
    )
    strategies: QueryStrategies = Field(
        default_factory=QueryStrategies,
        description="Optional retrieval strategy toggles.",
    )

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        """Reject whitespace-only queries while preserving user wording."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must contain non-whitespace text")
        return normalized


class CompareConfig(QueryStrategies):
    """One named strategy configuration for ``POST /chat/compare``."""

    name: str = Field(
        default="unknown",
        min_length=1,
        max_length=64,
        description="Display name for this configuration.",
    )


class CompareRequest(BaseModel):
    """Request body for the ``POST /chat/compare`` endpoint.

    Accepts a single query and a list of named strategy configurations to
    run in sequence for side-by-side comparison.
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's natural language query.",
    )
    configs: list[CompareConfig] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="Strategy configs, each with a 'name' and strategy booleans. Max 5.",
    )

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must contain non-whitespace text")
        return normalized


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------


class ServiceStatus(BaseModel):
    """Health status of a single infrastructure component."""

    name: str = Field(description="Service name (e.g., 'qdrant', 'redis').")
    healthy: bool = Field(description="Whether the service is reachable.")
    latency_ms: Optional[float] = Field(
        default=None,
        description="Round-trip latency to the service in milliseconds.",
    )
    detail: Optional[str] = Field(
        default=None,
        description="Additional diagnostic information.",
    )


class HealthResponse(BaseModel):
    """Response body for the ``GET /health`` endpoint."""

    status: str = Field(description="Overall system status: 'healthy' or 'degraded'.")
    service: str = Field(default="WikiMind Backend")
    components: list[ServiceStatus] = Field(
        default_factory=list,
        description="Per-component health status.",
    )

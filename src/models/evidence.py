"""Strict, immutable Pydantic v2 contracts for deterministic evidence assembly.

All models in this module are pure domain value objects with no presentation,
CLI, HTTP, or MCP dependencies.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EVIDENCE_SCHEMA_VERSION = 1
DEFAULT_EVIDENCE_BUDGET = 1200
MIN_EVIDENCE_BUDGET = 1
MAX_EVIDENCE_BUDGET = 100_000
DEFAULT_MAX_PASSAGES_PER_SOURCE = 3
MAX_PASSAGES_PER_SOURCE_LIMIT = 50
DEFAULT_NEIGHBOR_WINDOW = 0
MAX_NEIGHBOR_WINDOW = 3
ESTIMATED_TOKENIZER_ID = "oracle_whitespace_char_heuristic_v1"
CHAR_TOKENIZER_ID = "unicode_codepoints_v1"
ITEM_WRAPPER_OVERHEAD_UNITS = 16
ITEM_SEPARATOR_OVERHEAD_UNITS = 2
NO_MATCHING_EVIDENCE_MESSAGE = "No matching evidence found."
BUDGET_EXHAUSTED_MESSAGE = "Evidence budget exhausted before any passage could be included."


class EvidenceOptions(BaseModel):
    """Caller-controlled bounds and options for evidence assembly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_budget: int = Field(
        default=DEFAULT_EVIDENCE_BUDGET,
        ge=MIN_EVIDENCE_BUDGET,
        le=MAX_EVIDENCE_BUDGET,
    )
    budget_units: Literal["estimated_tokens", "chars"] = "estimated_tokens"
    max_passages_per_source: int = Field(
        default=DEFAULT_MAX_PASSAGES_PER_SOURCE,
        ge=1,
        le=MAX_PASSAGES_PER_SOURCE_LIMIT,
    )
    neighbor_window: int = Field(
        default=DEFAULT_NEIGHBOR_WINDOW,
        ge=0,
        le=MAX_NEIGHBOR_WINDOW,
    )
    allow_truncation: bool = True


class OmittedEvidence(BaseModel):
    """Structured record of a candidate passage excluded during assembly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passage_id: str
    source: str
    reason: Literal["budget_exceeded", "source_cap", "duplicate", "source_filter"]


class EvidenceItem(BaseModel):
    """Single assembled passage or contextual neighbor with intact provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passage_id: str
    title: str
    source: str
    source_uri: str
    source_revision: str | None = None
    section: str | None = None
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    citation: str
    text: str
    selection_reason: Literal[
        "primary_hit",
        "primary_hit_truncated",
        "neighbor_before",
        "neighbor_after",
    ]
    anchor_passage_id: str | None = None
    retrieval_rank: int | None = None
    budget_units_used: int = Field(ge=0)
    truncated: bool = False
    original_chars: int = Field(ge=0)
    retained_chars: int = Field(ge=0)


class EvidencePackage(BaseModel):
    """Deterministic, budget-bounded evidence package ready for synthesis or export."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    query: str
    status: Literal["ok", "no_matching_evidence", "budget_exhausted"]
    message: str | None = None
    index_generation_id: str | None = None
    retrieval_profile_id: str | None = None
    source_filter: str | None = None
    tokenizer_id: str
    accounting_mode: Literal["exact", "estimated"]
    budget_units: Literal["tokens", "estimated_tokens", "chars"]
    budget_limit: int = Field(ge=1)
    budget_used: int = Field(ge=0)
    max_passages_per_source: int = Field(ge=1)
    neighbor_window: int = Field(ge=0)
    adjacency_status: Literal["not_requested", "expanded", "partial", "unsupported"]
    adjacency_note: str | None = None
    truncated: bool
    deduplicated_count: int = Field(ge=0)
    omitted_count: int = Field(ge=0)
    omitted: list[OmittedEvidence] = Field(default_factory=list)
    items: list[EvidenceItem] = Field(default_factory=list)

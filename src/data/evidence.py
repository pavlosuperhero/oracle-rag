"""Pure, deterministic domain policy for bounded evidence assembly.

Assembles retrieval hits and optional snapshot-local neighbors into a strict
``EvidencePackage`` with explicit budget accounting, per-source caps,
non-destructive deduplication, and deterministic ordering.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from documents.chunks import Chunk
from models.evidence import (
    BUDGET_EXHAUSTED_MESSAGE,
    CHAR_TOKENIZER_ID,
    ESTIMATED_TOKENIZER_ID,
    EVIDENCE_SCHEMA_VERSION,
    ITEM_SEPARATOR_OVERHEAD_UNITS,
    ITEM_WRAPPER_OVERHEAD_UNITS,
    NO_MATCHING_EVIDENCE_MESSAGE,
    EvidenceItem,
    EvidenceOptions,
    EvidencePackage,
    OmittedEvidence,
)
from models.models import Passage

_ESTIMATED_CHARS_PER_TOKEN = 4
_UNRANKED_SORT_ORDER = 10**9
_NO_ADJACENCY_PROVIDER_NOTE = (
    "No adjacency provider available; structural ancestry requires Issue #28."
)
_SELECTION_ROLE_ORDER: dict[str, int] = {
    "neighbor_before": 0,
    "primary_hit": 1,
    "primary_hit_truncated": 1,
    "neighbor_after": 2,
}


class BudgetCounter(Protocol):
    """Port for deterministic budget accounting across text and item framing."""

    @property
    def tokenizer_id(self) -> str: ...

    @property
    def accounting_mode(self) -> Literal["exact", "estimated"]: ...

    @property
    def budget_units(self) -> Literal["tokens", "estimated_tokens", "chars"]: ...

    def count(self, text: str) -> int: ...

    def wrapper_overhead(self, title: str, citation: str) -> int: ...

    def separator_overhead(self) -> int: ...


class EstimatedTokenCounter:
    """Deterministic whitespace-and-character heuristic token counter."""

    @property
    def tokenizer_id(self) -> str:
        return ESTIMATED_TOKENIZER_ID

    @property
    def accounting_mode(self) -> Literal["exact", "estimated"]:
        return "estimated"

    @property
    def budget_units(self) -> Literal["tokens", "estimated_tokens", "chars"]:
        return "estimated_tokens"

    def count(self, text: str) -> int:
        if not text:
            return 0
        char_estimate = (len(text) + _ESTIMATED_CHARS_PER_TOKEN - 1) // _ESTIMATED_CHARS_PER_TOKEN
        return max(len(text.split()), char_estimate)

    def wrapper_overhead(self, title: str, citation: str) -> int:
        return max(ITEM_WRAPPER_OVERHEAD_UNITS, self.count(f"{title}\n{citation}"))

    def separator_overhead(self) -> int:
        return ITEM_SEPARATOR_OVERHEAD_UNITS


class CharBudgetCounter:
    """Exact Unicode codepoint budget counter."""

    @property
    def tokenizer_id(self) -> str:
        return CHAR_TOKENIZER_ID

    @property
    def accounting_mode(self) -> Literal["exact", "estimated"]:
        return "exact"

    @property
    def budget_units(self) -> Literal["tokens", "estimated_tokens", "chars"]:
        return "chars"

    def count(self, text: str) -> int:
        return len(text)

    def wrapper_overhead(self, title: str, citation: str) -> int:
        return len(title) + len(citation) + ITEM_WRAPPER_OVERHEAD_UNITS

    def separator_overhead(self) -> int:
        return ITEM_SEPARATOR_OVERHEAD_UNITS


def default_budget_counter(
    budget_units: Literal["estimated_tokens", "chars"],
) -> BudgetCounter:
    """Return the built-in deterministic counter for ``budget_units``."""
    if budget_units == "estimated_tokens":
        return EstimatedTokenCounter()
    if budget_units == "chars":
        return CharBudgetCounter()
    raise ValueError(f"Unsupported budget_units: {budget_units!r}")


@dataclass(frozen=True)
class NeighborCandidate:
    """Adjacent passage candidate discovered relative to an anchor passage."""

    chunk: Chunk
    direction: Literal["neighbor_before", "neighbor_after"]
    distance: int


@dataclass(frozen=True)
class NeighborLookup:
    """Result of querying an adjacency provider for one anchor passage."""

    neighbors: tuple[NeighborCandidate, ...]
    supported: bool
    reason: str | None = None


class AdjacencyProvider(Protocol):
    """Port for resolving verified neighboring passages within a snapshot."""

    def neighbors_for(
        self,
        passage_id: str,
        *,
        window: int,
        source_filter: str | None = None,
    ) -> NeighborLookup: ...


def _matches_source_filter(source: str, source_filter: str | None) -> bool:
    if source_filter is None:
        return True
    return source_filter.casefold() in source.casefold()


def _line_step_relation(
    *,
    step: Chunk,
    candidate: Chunk,
    direction: Literal["neighbor_before", "neighbor_after"],
) -> Literal["adjacent", "ambiguous", "stop"]:
    """Classify the line-coordinate relationship between two same-source chunks."""
    prev, curr = (candidate, step) if direction == "neighbor_before" else (step, candidate)
    prev_start, prev_end = prev.line_start, prev.line_end
    curr_start, curr_end = curr.line_start, curr.line_end
    if prev_start is None or prev_end is None or curr_start is None or curr_end is None:
        return "stop"
    if prev_start == curr_start and prev_end == curr_end:
        return "ambiguous"
    monotonic = prev_start <= curr_start and prev_end <= curr_end
    strict_progress = prev_start < curr_start or prev_end < curr_end
    touching_or_overlapping = prev_end + 1 >= curr_start
    if monotonic and strict_progress and touching_or_overlapping:
        return "adjacent"
    return "stop"


class SnapshotAdjacencyProvider:
    """Resolve verified monotonic neighbors from a single immutable chunk snapshot."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        index_generation_id: str | None = None,
    ) -> None:
        self._chunks: tuple[Chunk, ...] = tuple(chunks)
        self._index_generation_id = index_generation_id
        self._index_by_id: dict[str, int] = {}
        self._page_counts: dict[tuple[Path, int], int] = defaultdict(int)
        self._line_span_counts: dict[tuple[Path, int, int], int] = defaultdict(int)
        for idx, chunk in enumerate(self._chunks):
            if chunk.id not in self._index_by_id:
                self._index_by_id[chunk.id] = idx
            if chunk.page is not None:
                self._page_counts[(chunk.source, chunk.page)] += 1
            if chunk.line_start is not None and chunk.line_end is not None:
                self._line_span_counts[(chunk.source, chunk.line_start, chunk.line_end)] += 1

    @property
    def index_generation_id(self) -> str | None:
        return self._index_generation_id

    def _walk_direction(
        self,
        *,
        anchor_idx: int,
        anchor: Chunk,
        window: int,
        direction: Literal["neighbor_before", "neighbor_after"],
        use_lines: bool,
        source_filter: str | None,
    ) -> tuple[list[NeighborCandidate], str | None]:
        found: list[NeighborCandidate] = []
        step = anchor
        delta = -1 if direction == "neighbor_before" else 1
        for distance in range(1, window + 1):
            idx = anchor_idx + delta * distance
            if idx < 0 or idx >= len(self._chunks):
                break
            candidate = self._chunks[idx]
            if candidate.source != anchor.source:
                break
            if not _matches_source_filter(str(candidate.source), source_filter):
                break
            if use_lines:
                relation = _line_step_relation(
                    step=step,
                    candidate=candidate,
                    direction=direction,
                )
                if relation == "ambiguous":
                    return [], "ambiguous_line_coordinates_issue_28"
                if relation == "stop":
                    break
                if (
                    candidate.line_start is not None
                    and candidate.line_end is not None
                    and self._line_span_counts[
                        (candidate.source, candidate.line_start, candidate.line_end)
                    ]
                    > 1
                ):
                    return [], "ambiguous_line_coordinates_issue_28"
            else:
                if step.page is None or candidate.page is None:
                    break
                expected_page = step.page + delta
                if candidate.page == step.page:
                    return [], "ambiguous_same_page_adjacency_issue_28"
                if candidate.page != expected_page:
                    break
                if self._page_counts[(candidate.source, candidate.page)] > 1:
                    return [], "ambiguous_same_page_adjacency_issue_28"
            found.append(
                NeighborCandidate(chunk=candidate, direction=direction, distance=distance)
            )
            step = candidate
        return found, None

    def neighbors_for(
        self,
        passage_id: str,
        *,
        window: int,
        source_filter: str | None = None,
    ) -> NeighborLookup:
        if window <= 0:
            return NeighborLookup(neighbors=(), supported=True, reason=None)
        anchor_idx = self._index_by_id.get(passage_id)
        if anchor_idx is None:
            return NeighborLookup(
                neighbors=(),
                supported=False,
                reason="passage_not_in_snapshot",
            )
        anchor = self._chunks[anchor_idx]
        line_start, line_end = anchor.line_start, anchor.line_end
        has_lines = line_start is not None and line_end is not None
        has_page = anchor.page is not None
        if not has_lines and not has_page:
            return NeighborLookup(
                neighbors=(),
                supported=False,
                reason="missing_verifiable_coordinates_issue_28",
            )
        if line_start is not None and line_end is not None:
            if self._line_span_counts[(anchor.source, line_start, line_end)] > 1:
                return NeighborLookup(
                    neighbors=(),
                    supported=False,
                    reason="ambiguous_line_coordinates_issue_28",
                )
        elif anchor.page is not None and self._page_counts[(anchor.source, anchor.page)] > 1:
            return NeighborLookup(
                neighbors=(),
                supported=False,
                reason="ambiguous_same_page_adjacency_issue_28",
            )
        before, before_error = self._walk_direction(
            anchor_idx=anchor_idx,
            anchor=anchor,
            window=window,
            direction="neighbor_before",
            use_lines=has_lines,
            source_filter=source_filter,
        )
        if before_error is not None:
            return NeighborLookup(neighbors=(), supported=False, reason=before_error)
        after, after_error = self._walk_direction(
            anchor_idx=anchor_idx,
            anchor=anchor,
            window=window,
            direction="neighbor_after",
            use_lines=has_lines,
            source_filter=source_filter,
        )
        if after_error is not None:
            return NeighborLookup(neighbors=(), supported=False, reason=after_error)
        return NeighborLookup(neighbors=tuple(before + after), supported=True, reason=None)


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _chunk_source_uri(source: Path) -> str:
    return source.as_uri() if source.is_absolute() else str(source)


def _resolve_source_revision(
    source: str,
    source_uri: str,
    source_revisions: Mapping[str, str | None] | None,
) -> str | None:
    if not source_revisions:
        return None
    if source in source_revisions:
        return source_revisions[source]
    if source_uri in source_revisions:
        return source_revisions[source_uri]
    source_name = Path(source).name
    if source_name in source_revisions:
        return source_revisions[source_name]
    return None


def _truncate_to_budget(
    text: str,
    available_budget: int,
    counter: BudgetCounter,
) -> str | None:
    """Return the largest Unicode prefix fitting ``available_budget``, preferring word breaks."""
    if available_budget <= 0 or not text:
        return None
    lo = 0
    hi = len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter.count(text[:mid]) <= available_budget:
            lo = mid
        else:
            hi = mid - 1
    best_len = lo
    if best_len <= 0:
        return None

    if best_len < len(text):
        if text[best_len].isspace():
            trimmed = text[:best_len].rstrip()
            if trimmed and counter.count(trimmed) <= available_budget:
                return trimmed
        else:
            ws_idx = -1
            for idx in range(best_len - 1, -1, -1):
                if text[idx].isspace():
                    ws_idx = idx
                    break
            if ws_idx > 0:
                candidate = text[:ws_idx].rstrip()
                if (
                    candidate
                    and len(candidate) * 2 >= best_len
                    and counter.count(candidate) <= available_budget
                ):
                    return candidate

    prefix = text[:best_len].rstrip()
    if prefix and counter.count(prefix) <= available_budget:
        return prefix
    raw_prefix = text[:best_len]
    return raw_prefix if counter.count(raw_prefix) <= available_budget else None


def _resolve_adjacency_status(
    *,
    neighbor_window: int,
    adjacency: AdjacencyProvider | None,
    supported_lookups: int,
    unsupported_lookups: int,
    unsupported_reasons: Sequence[str],
) -> tuple[Literal["not_requested", "expanded", "partial", "unsupported"], str | None]:
    if neighbor_window == 0:
        return "not_requested", None
    if adjacency is None:
        return "unsupported", _NO_ADJACENCY_PROVIDER_NOTE
    if supported_lookups > 0 and unsupported_lookups == 0:
        return "expanded", None
    unique_reasons = sorted(set(unsupported_reasons))
    note = (
        "; ".join(unique_reasons)
        if unique_reasons
        else "Adjacency could not be verified for one or more passages."
    )
    if supported_lookups > 0 and unsupported_lookups > 0:
        return "partial", note
    if unsupported_lookups > 0:
        return "unsupported", note
    return "not_requested", None


def _sort_evidence_items(items: Sequence[EvidenceItem]) -> list[EvidenceItem]:
    source_best_rank: dict[str, int] = {}
    for item in items:
        source_key = item.source.casefold()
        if item.retrieval_rank is not None:
            previous = source_best_rank.get(source_key)
            if previous is None or item.retrieval_rank < previous:
                source_best_rank[source_key] = item.retrieval_rank

    def sort_key(item: EvidenceItem) -> tuple[int, int, int, int, int, int, str]:
        return (
            source_best_rank.get(item.source.casefold(), _UNRANKED_SORT_ORDER),
            item.page or 0,
            item.line_start or 0,
            item.line_end or 0,
            _SELECTION_ROLE_ORDER[item.selection_reason],
            item.retrieval_rank if item.retrieval_rank is not None else _UNRANKED_SORT_ORDER,
            item.passage_id,
        )

    return sorted(items, key=sort_key)


@dataclass
class _AssemblyState:
    options: EvidenceOptions
    counter: BudgetCounter
    source_revisions: Mapping[str, str | None] | None
    items: list[EvidenceItem] = field(default_factory=list)
    omitted: list[OmittedEvidence] = field(default_factory=list)
    seen_ids: set[str] = field(default_factory=set)
    seen_texts: set[tuple[str, str]] = field(default_factory=set)
    seen_line_spans: dict[str, list[tuple[int, int, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    source_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    budget_used: int = 0
    deduplicated_count: int = 0
    truncated: bool = False

    def is_duplicate(
        self,
        *,
        passage_id: str,
        source: str,
        text: str,
        line_start: int | None,
        line_end: int | None,
    ) -> bool:
        if passage_id in self.seen_ids:
            return True
        source_key = source.casefold()
        normalized = _normalize_text(text)
        if (source_key, normalized) in self.seen_texts:
            return True
        if line_start is not None and line_end is not None:
            for existing_start, existing_end, existing_text in self.seen_line_spans[source_key]:
                if existing_start < line_start and line_end < existing_end:
                    return True
                if (
                    existing_start <= line_start
                    and line_end <= existing_end
                    and normalized in existing_text
                ):
                    return True
        return False

    def record_duplicate(self, passage_id: str, source: str) -> None:
        self.deduplicated_count += 1
        self.omitted.append(
            OmittedEvidence(passage_id=passage_id, source=source, reason="duplicate")
        )

    def record_omitted(
        self,
        passage_id: str,
        source: str,
        reason: Literal["budget_exceeded", "source_cap", "duplicate", "source_filter"],
    ) -> None:
        self.omitted.append(OmittedEvidence(passage_id=passage_id, source=source, reason=reason))
        if reason == "budget_exceeded":
            self.truncated = True

    def accept(self, item: EvidenceItem, *, original_text: str, separator_cost: int) -> None:
        source_key = item.source.casefold()
        normalized = _normalize_text(original_text)
        self.items.append(item)
        self.seen_ids.add(item.passage_id)
        self.seen_texts.add((source_key, normalized))
        if item.line_start is not None and item.line_end is not None:
            self.seen_line_spans[source_key].append((item.line_start, item.line_end, normalized))
        self.source_counts[source_key] += 1
        self.budget_used += separator_cost + item.budget_units_used
        if item.truncated:
            self.truncated = True

    def try_add_primary(self, passage: Passage, retrieval_rank: int) -> EvidenceItem | None:
        if self.is_duplicate(
            passage_id=passage.id,
            source=passage.source,
            text=passage.text,
            line_start=passage.line_start,
            line_end=passage.line_end,
        ):
            self.record_duplicate(passage.id, passage.source)
            return None

        source_key = passage.source.casefold()
        if self.source_counts[source_key] >= self.options.max_passages_per_source:
            self.record_omitted(passage.id, passage.source, "source_cap")
            return None

        sep_cost = self.counter.separator_overhead() if self.items else 0
        wrapper_cost = self.counter.wrapper_overhead(passage.title, passage.citation)
        text_cost = self.counter.count(passage.text)
        remaining_budget = self.options.max_budget - self.budget_used

        kept_text = passage.text
        selection_reason: Literal["primary_hit", "primary_hit_truncated"] = "primary_hit"
        item_truncated = False

        if sep_cost + wrapper_cost + text_cost > remaining_budget:
            if not self.options.allow_truncation:
                self.record_omitted(passage.id, passage.source, "budget_exceeded")
                return None
            available_text_budget = remaining_budget - sep_cost - wrapper_cost
            truncated_prefix = _truncate_to_budget(
                passage.text, available_text_budget, self.counter
            )
            if truncated_prefix is None:
                self.record_omitted(passage.id, passage.source, "budget_exceeded")
                return None
            kept_text = truncated_prefix
            text_cost = self.counter.count(kept_text)
            selection_reason = "primary_hit_truncated"
            item_truncated = True

        item = EvidenceItem(
            passage_id=passage.id,
            title=passage.title,
            source=passage.source,
            source_uri=passage.source_uri,
            source_revision=_resolve_source_revision(
                passage.source, passage.source_uri, self.source_revisions
            ),
            section=None,
            page=passage.page,
            line_start=passage.line_start,
            line_end=passage.line_end,
            char_start=None,
            char_end=None,
            citation=passage.citation,
            text=kept_text,
            selection_reason=selection_reason,
            anchor_passage_id=None,
            retrieval_rank=retrieval_rank,
            budget_units_used=wrapper_cost + text_cost,
            truncated=item_truncated,
            original_chars=len(passage.text),
            retained_chars=len(kept_text),
        )
        self.accept(item, original_text=passage.text, separator_cost=sep_cost)
        return item

    def try_add_neighbor(
        self,
        candidate: NeighborCandidate,
        *,
        anchor_passage_id: str,
        source_filter: str | None,
    ) -> EvidenceItem | None:
        chunk = candidate.chunk
        source = str(chunk.source)
        if not _matches_source_filter(source, source_filter):
            self.record_omitted(chunk.id, source, "source_filter")
            return None
        if self.is_duplicate(
            passage_id=chunk.id,
            source=source,
            text=chunk.text,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
        ):
            self.record_duplicate(chunk.id, source)
            return None

        source_key = source.casefold()
        if self.source_counts[source_key] >= self.options.max_passages_per_source:
            self.record_omitted(chunk.id, source, "source_cap")
            return None

        sep_cost = self.counter.separator_overhead() if self.items else 0
        wrapper_cost = self.counter.wrapper_overhead(chunk.title, chunk.citation)
        text_cost = self.counter.count(chunk.text)
        remaining_budget = self.options.max_budget - self.budget_used
        if sep_cost + wrapper_cost + text_cost > remaining_budget:
            self.record_omitted(chunk.id, source, "budget_exceeded")
            return None

        source_uri = _chunk_source_uri(chunk.source)
        item = EvidenceItem(
            passage_id=chunk.id,
            title=chunk.title,
            source=source,
            source_uri=source_uri,
            source_revision=_resolve_source_revision(source, source_uri, self.source_revisions),
            section=None,
            page=chunk.page,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            char_start=None,
            char_end=None,
            citation=chunk.citation,
            text=chunk.text,
            selection_reason=candidate.direction,
            anchor_passage_id=anchor_passage_id,
            retrieval_rank=None,
            budget_units_used=wrapper_cost + text_cost,
            truncated=False,
            original_chars=len(chunk.text),
            retained_chars=len(chunk.text),
        )
        self.accept(item, original_text=chunk.text, separator_cost=sep_cost)
        return item


def assemble_evidence(
    *,
    query: str,
    hits: Sequence[Passage],
    options: EvidenceOptions,
    index_generation_id: str | None = None,
    retrieval_profile_id: str | None = None,
    source_revisions: Mapping[str, str | None] | None = None,
    adjacency: AdjacencyProvider | None = None,
    counter: BudgetCounter | None = None,
    source_filter: str | None = None,
    empty_message: str | None = None,
) -> EvidencePackage:
    """Assemble ranked retrieval hits into a deterministic, budget-bounded EvidencePackage."""
    active_counter = (
        counter if counter is not None else default_budget_counter(options.budget_units)
    )
    state = _AssemblyState(
        options=options,
        counter=active_counter,
        source_revisions=source_revisions,
    )

    eligible_hits: list[tuple[int, Passage]] = []
    for rank, passage in enumerate(hits, 1):
        if _matches_source_filter(passage.source, source_filter):
            eligible_hits.append((rank, passage))
        else:
            state.record_omitted(passage.id, passage.source, "source_filter")

    if not eligible_hits:
        adj_status: Literal["not_requested", "expanded", "partial", "unsupported"] = (
            "not_requested"
            if options.neighbor_window == 0
            else ("unsupported" if adjacency is None else "not_requested")
        )
        adj_note = _NO_ADJACENCY_PROVIDER_NOTE if adj_status == "unsupported" else None
        return EvidencePackage(
            schema_version=EVIDENCE_SCHEMA_VERSION,
            query=query,
            status="no_matching_evidence",
            message=empty_message or NO_MATCHING_EVIDENCE_MESSAGE,
            index_generation_id=index_generation_id,
            retrieval_profile_id=retrieval_profile_id,
            source_filter=source_filter,
            tokenizer_id=active_counter.tokenizer_id,
            accounting_mode=active_counter.accounting_mode,
            budget_units=active_counter.budget_units,
            budget_limit=options.max_budget,
            budget_used=0,
            max_passages_per_source=options.max_passages_per_source,
            neighbor_window=options.neighbor_window,
            adjacency_status=adj_status,
            adjacency_note=adj_note,
            truncated=False,
            deduplicated_count=0,
            omitted_count=len(state.omitted),
            omitted=state.omitted,
            items=[],
        )

    accepted_primaries: list[EvidenceItem] = []
    for rank, passage in eligible_hits:
        added = state.try_add_primary(passage, rank)
        if added is not None:
            accepted_primaries.append(added)

    supported_lookups = 0
    unsupported_lookups = 0
    unsupported_reasons: list[str] = []
    if options.neighbor_window > 0 and adjacency is not None:
        for primary in accepted_primaries:
            lookup = adjacency.neighbors_for(
                primary.passage_id,
                window=options.neighbor_window,
                source_filter=source_filter,
            )
            if lookup.supported:
                supported_lookups += 1
            else:
                unsupported_lookups += 1
                if lookup.reason:
                    unsupported_reasons.append(lookup.reason)
                continue
            ordered_neighbors = sorted(
                lookup.neighbors,
                key=lambda cand: (cand.distance, _SELECTION_ROLE_ORDER[cand.direction]),
            )
            for neighbor in ordered_neighbors:
                state.try_add_neighbor(
                    neighbor,
                    anchor_passage_id=primary.passage_id,
                    source_filter=source_filter,
                )

    adjacency_status, adjacency_note = _resolve_adjacency_status(
        neighbor_window=options.neighbor_window,
        adjacency=adjacency,
        supported_lookups=supported_lookups,
        unsupported_lookups=unsupported_lookups,
        unsupported_reasons=unsupported_reasons,
    )

    if not state.items:
        return EvidencePackage(
            schema_version=EVIDENCE_SCHEMA_VERSION,
            query=query,
            status="budget_exhausted",
            message=BUDGET_EXHAUSTED_MESSAGE,
            index_generation_id=index_generation_id,
            retrieval_profile_id=retrieval_profile_id,
            source_filter=source_filter,
            tokenizer_id=active_counter.tokenizer_id,
            accounting_mode=active_counter.accounting_mode,
            budget_units=active_counter.budget_units,
            budget_limit=options.max_budget,
            budget_used=0,
            max_passages_per_source=options.max_passages_per_source,
            neighbor_window=options.neighbor_window,
            adjacency_status=adjacency_status,
            adjacency_note=adjacency_note,
            truncated=True,
            deduplicated_count=state.deduplicated_count,
            omitted_count=len(state.omitted),
            omitted=state.omitted,
            items=[],
        )

    ordered_items = _sort_evidence_items(state.items)
    return EvidencePackage(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        query=query,
        status="ok",
        message=None,
        index_generation_id=index_generation_id,
        retrieval_profile_id=retrieval_profile_id,
        source_filter=source_filter,
        tokenizer_id=active_counter.tokenizer_id,
        accounting_mode=active_counter.accounting_mode,
        budget_units=active_counter.budget_units,
        budget_limit=options.max_budget,
        budget_used=state.budget_used,
        max_passages_per_source=options.max_passages_per_source,
        neighbor_window=options.neighbor_window,
        adjacency_status=adjacency_status,
        adjacency_note=adjacency_note,
        truncated=state.truncated,
        deduplicated_count=state.deduplicated_count,
        omitted_count=len(state.omitted),
        omitted=state.omitted,
        items=ordered_items,
    )

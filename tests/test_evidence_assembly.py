"""Unit tests for deterministic evidence assembly domain contracts and policy."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from data.evidence import (
    CharBudgetCounter,
    EstimatedTokenCounter,
    NeighborCandidate,
    NeighborLookup,
    SnapshotAdjacencyProvider,
    assemble_evidence,
    default_budget_counter,
)
from documents.chunks import Chunk
from models.evidence import (
    BUDGET_EXHAUSTED_MESSAGE,
    CHAR_TOKENIZER_ID,
    ESTIMATED_TOKENIZER_ID,
    EVIDENCE_SCHEMA_VERSION,
    ITEM_SEPARATOR_OVERHEAD_UNITS,
    ITEM_WRAPPER_OVERHEAD_UNITS,
    NO_MATCHING_EVIDENCE_MESSAGE,
    EvidenceOptions,
)
from models.models import Passage


class FakeCounter:
    """Injected exact token counter fake for deterministic budget tests."""

    def __init__(
        self,
        *,
        wrapper_cost: int = 5,
        separator_cost: int = 3,
    ) -> None:
        self._wrapper_cost = wrapper_cost
        self._separator_cost = separator_cost

    @property
    def tokenizer_id(self) -> str:
        return "fake_exact_tokens_v1"

    @property
    def accounting_mode(self) -> Literal["exact", "estimated"]:
        return "exact"

    @property
    def budget_units(self) -> Literal["tokens", "estimated_tokens", "chars"]:
        return "tokens"

    def count(self, text: str) -> int:
        return len(text)

    def wrapper_overhead(self, title: str, citation: str) -> int:
        return self._wrapper_cost

    def separator_overhead(self) -> int:
        return self._separator_cost


class FakeAdjacencyProvider:
    """Injected adjacency provider fake returning canned lookups per passage_id."""

    def __init__(self, lookups: dict[str, NeighborLookup]) -> None:
        self._lookups = lookups
        self.calls: list[tuple[str, int, str | None]] = []

    def neighbors_for(
        self,
        passage_id: str,
        *,
        window: int,
        source_filter: str | None = None,
    ) -> NeighborLookup:
        self.calls.append((passage_id, window, source_filter))
        return self._lookups.get(
            passage_id,
            NeighborLookup(neighbors=(), supported=False, reason="missing_fake_lookup"),
        )


def make_chunk(
    chunk_id: str,
    source: str,
    text: str,
    *,
    title: str = "Doc Title",
    page: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        source=Path(source),
        title=title,
        text=text,
        page=page,
        line_start=line_start,
        line_end=line_end,
    )


def make_passage(
    chunk: Chunk,
    *,
    score: float = 0.5,
) -> Passage:
    source_uri = chunk.source.as_uri() if chunk.source.is_absolute() else str(chunk.source)
    return Passage(
        id=chunk.id,
        text=chunk.text,
        title=chunk.title,
        source=str(chunk.source),
        source_uri=source_uri,
        page=chunk.page,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
        citation=chunk.citation,
        score=score,
        semantic_score=score,
        keyword_score=score,
    )


def test_models_are_strict_and_immutable() -> None:
    opts = EvidenceOptions(max_budget=250, budget_units="chars")
    with pytest.raises(ValidationError):
        opts.max_budget = 500  # type: ignore[misc]
    with pytest.raises(ValidationError):
        EvidenceOptions(max_budget=0)
    with pytest.raises(ValidationError):
        EvidenceOptions(unknown_field=1)  # type: ignore[call-arg]


def test_deterministic_repeatability_on_fixed_inputs() -> None:
    c1 = make_chunk("p1", "/docs/alpha.md", "Alpha context before.", line_start=1, line_end=5)
    c2 = make_chunk("p2", "/docs/alpha.md", "Alpha primary match.", line_start=6, line_end=10)
    c3 = make_chunk("p3", "/docs/alpha.md", "Alpha context after.", line_start=11, line_end=15)
    c4 = make_chunk("p4", "/docs/beta.md", "Beta primary match.", line_start=1, line_end=4)
    provider = SnapshotAdjacencyProvider([c1, c2, c3, c4], index_generation_id="gen-1")
    hits = [make_passage(c2, score=0.9), make_passage(c4, score=0.8)]
    options = EvidenceOptions(max_budget=600, budget_units="estimated_tokens", neighbor_window=1)

    first = assemble_evidence(
        query="alpha beta",
        hits=hits,
        options=options,
        index_generation_id="gen-1",
        retrieval_profile_id="prof-1",
        source_revisions={"/docs/alpha.md": "rev-a", "/docs/beta.md": "rev-b"},
        adjacency=provider,
    )
    second = assemble_evidence(
        query="alpha beta",
        hits=hits,
        options=options,
        index_generation_id="gen-1",
        retrieval_profile_id="prof-1",
        source_revisions={"/docs/alpha.md": "rev-a", "/docs/beta.md": "rev-b"},
        adjacency=provider,
    )

    assert first.model_dump() == second.model_dump()
    assert first.schema_version == EVIDENCE_SCHEMA_VERSION
    assert first.status == "ok"
    assert first.adjacency_status == "expanded"


def test_stable_ordering_by_source_rank_and_document_order() -> None:
    b1 = make_chunk("b1", "/docs/beta.md", "Beta before.", line_start=1, line_end=5)
    b2 = make_chunk("b2", "/docs/beta.md", "Beta hit.", line_start=6, line_end=10)
    b3 = make_chunk("b3", "/docs/beta.md", "Beta after.", line_start=11, line_end=15)
    a1 = make_chunk("a1", "/docs/alpha.md", "Alpha later lines.", line_start=20, line_end=25)
    a2 = make_chunk("a2", "/docs/alpha.md", "Alpha earlier lines.", line_start=1, line_end=5)
    provider = SnapshotAdjacencyProvider([b1, b2, b3, a2, a1])

    # Beta is ranked #1, Alpha is ranked #2 (with later lines ranked before earlier lines)
    hits = [
        make_passage(b2, score=0.95),
        make_passage(a1, score=0.85),
        make_passage(a2, score=0.75),
    ]
    package = assemble_evidence(
        query="ordering",
        hits=hits,
        options=EvidenceOptions(max_budget=2000, max_passages_per_source=5, neighbor_window=1),
        adjacency=provider,
    )

    assert [item.passage_id for item in package.items] == ["b1", "b2", "b3", "a2", "a1"]
    assert [item.selection_reason for item in package.items] == [
        "neighbor_before",
        "primary_hit",
        "neighbor_after",
        "primary_hit",
        "primary_hit",
    ]


def test_exact_wrapper_and_separator_budget_accounting_chars_and_tokens() -> None:
    c1 = make_chunk(
        "u1", "/docs/uni.md", "日本語テスト 🚀 alpha", title="T1", line_start=1, line_end=2
    )
    c2 = make_chunk(
        "u2", "/docs/uni.md", "Second passage 🎉", title="T2", line_start=3, line_end=4
    )
    hits = [make_passage(c1), make_passage(c2)]

    # Exact char counter
    char_counter = default_budget_counter("chars")
    assert isinstance(char_counter, CharBudgetCounter)
    char_pkg = assemble_evidence(
        query="unicode",
        hits=hits,
        options=EvidenceOptions(max_budget=500, budget_units="chars"),
    )
    expected_item_1 = char_counter.wrapper_overhead(c1.title, c1.citation) + len(c1.text)
    expected_item_2 = char_counter.wrapper_overhead(c2.title, c2.citation) + len(c2.text)
    assert char_pkg.tokenizer_id == CHAR_TOKENIZER_ID
    assert char_pkg.accounting_mode == "exact"
    assert char_pkg.budget_units == "chars"
    assert [item.budget_units_used for item in char_pkg.items] == [
        expected_item_1,
        expected_item_2,
    ]
    assert char_pkg.budget_used == expected_item_1 + expected_item_2 + ITEM_SEPARATOR_OVERHEAD_UNITS
    assert char_pkg.budget_used <= char_pkg.budget_limit

    # Estimated token counter
    est_counter = default_budget_counter("estimated_tokens")
    assert isinstance(est_counter, EstimatedTokenCounter)
    est_pkg = assemble_evidence(
        query="unicode",
        hits=hits,
        options=EvidenceOptions(max_budget=500, budget_units="estimated_tokens"),
    )
    expected_est_1 = est_counter.wrapper_overhead(c1.title, c1.citation) + est_counter.count(
        c1.text
    )
    expected_est_2 = est_counter.wrapper_overhead(c2.title, c2.citation) + est_counter.count(
        c2.text
    )
    assert est_pkg.tokenizer_id == ESTIMATED_TOKENIZER_ID
    assert est_pkg.accounting_mode == "estimated"
    assert est_pkg.budget_units == "estimated_tokens"
    assert est_pkg.budget_used == expected_est_1 + expected_est_2 + ITEM_SEPARATOR_OVERHEAD_UNITS
    assert est_pkg.budget_used <= est_pkg.budget_limit

    # Injected FakeCounter verifying exact separator boundary prevents over-budget inclusion
    fake_counter = FakeCounter(wrapper_cost=10, separator_cost=4)
    # Item 1 cost = 10 + len(c1.text); Item 2 cost = 10 + len(c2.text); separator = 4
    exact_fit_for_two = (10 + len(c1.text)) + 4 + (10 + len(c2.text))
    pkg_exact = assemble_evidence(
        query="exact",
        hits=hits,
        options=EvidenceOptions(max_budget=exact_fit_for_two, allow_truncation=False),
        counter=fake_counter,
    )
    assert len(pkg_exact.items) == 2
    assert pkg_exact.budget_used == exact_fit_for_two
    assert pkg_exact.truncated is False

    # 1 unit short (because of separator overhead) must omit item 2 when allow_truncation=False
    pkg_short = assemble_evidence(
        query="short",
        hits=hits,
        options=EvidenceOptions(max_budget=exact_fit_for_two - 1, allow_truncation=False),
        counter=fake_counter,
    )
    assert [item.passage_id for item in pkg_short.items] == ["u1"]
    assert pkg_short.budget_used == 10 + len(c1.text)
    assert pkg_short.budget_used <= pkg_short.budget_limit
    assert pkg_short.truncated is True
    assert [(o.passage_id, o.reason) for o in pkg_short.omitted] == [("u2", "budget_exceeded")]


def test_source_caps_enforced_across_hits_and_neighbors() -> None:
    c1 = make_chunk("s1", "/docs/book.md", "First.", line_start=1, line_end=2)
    c2 = make_chunk("s2", "/docs/book.md", "Second.", line_start=3, line_end=4)
    c3 = make_chunk("s3", "/docs/book.md", "Third.", line_start=5, line_end=6)
    c4 = make_chunk("s4", "/docs/book.md", "Fourth.", line_start=7, line_end=8)
    provider = SnapshotAdjacencyProvider([c1, c2, c3, c4])

    pkg = assemble_evidence(
        query="cap",
        hits=[make_passage(c2), make_passage(c4)],
        options=EvidenceOptions(max_budget=2000, max_passages_per_source=2, neighbor_window=1),
        adjacency=provider,
    )

    assert [item.passage_id for item in pkg.items] == ["s2", "s4"]
    cap_omissions = [o for o in pkg.omitted if o.reason == "source_cap"]
    assert {o.passage_id for o in cap_omissions} == {"s1", "s3"}


def test_deduplication_and_non_destructive_partial_overlap() -> None:
    # Exact duplicate ID, whitespace-normalized text duplicate, contained line span,
    # and partial line overlap (1-10 vs 8-18) which must BOTH be preserved intact.
    primary = make_chunk(
        "p1", "/docs/guide.md", "Alpha   beta\ngamma.", line_start=1, line_end=10
    )
    dup_id = make_chunk("p1", "/docs/guide.md", "Alpha   beta\ngamma.", line_start=1, line_end=10)
    dup_ws = make_chunk("p2", "/docs/guide.md", "Alpha beta gamma.", line_start=30, line_end=35)
    contained = make_chunk(
        "p3", "/docs/guide.md", "Inner subset text.", line_start=3, line_end=8
    )
    overlap = make_chunk(
        "p4", "/docs/guide.md", "Overlapping tail text.", line_start=8, line_end=18
    )

    pkg = assemble_evidence(
        query="dedupe",
        hits=[
            make_passage(primary),
            make_passage(dup_id),
            make_passage(dup_ws),
            make_passage(contained),
            make_passage(overlap),
        ],
        options=EvidenceOptions(max_budget=2000, max_passages_per_source=10),
    )

    assert [item.passage_id for item in pkg.items] == ["p1", "p4"]
    assert pkg.items[0].citation == primary.citation
    assert pkg.items[1].citation == overlap.citation
    assert pkg.items[0].text == primary.text
    assert pkg.items[1].text == overlap.text
    assert pkg.deduplicated_count == 3
    assert [(o.passage_id, o.reason) for o in pkg.omitted] == [
        ("p1", "duplicate"),
        ("p2", "duplicate"),
        ("p3", "duplicate"),
    ]


def test_overlapping_line_ranges_are_valid_adjacent_neighbors_preserved_intact() -> None:
    c1 = make_chunk("o1", "/docs/overlap.md", "Lines 1 to 10.", line_start=1, line_end=10)
    c2 = make_chunk("o2", "/docs/overlap.md", "Lines 8 to 18.", line_start=8, line_end=18)
    c3 = make_chunk("o3", "/docs/overlap.md", "Lines 15 to 25.", line_start=15, line_end=25)
    provider = SnapshotAdjacencyProvider([c1, c2, c3])

    pkg = assemble_evidence(
        query="overlap",
        hits=[make_passage(c2)],
        options=EvidenceOptions(max_budget=2000, neighbor_window=1),
        adjacency=provider,
    )

    assert pkg.adjacency_status == "expanded"
    assert [item.passage_id for item in pkg.items] == ["o1", "o2", "o3"]
    assert [item.selection_reason for item in pkg.items] == [
        "neighbor_before",
        "primary_hit",
        "neighbor_after",
    ]
    assert pkg.items[0].citation == "/docs/overlap.md, line, 1-10"
    assert pkg.items[1].citation == "/docs/overlap.md, line, 8-18"
    assert pkg.items[2].citation == "/docs/overlap.md, line, 15-25"


def test_shared_neighbor_between_two_hits_deduplicated_once() -> None:
    c1 = make_chunk("c1", "/docs/book.md", "Chunk 1.", line_start=1, line_end=5)
    c2 = make_chunk("c2", "/docs/book.md", "Shared middle.", line_start=6, line_end=10)
    c3 = make_chunk("c3", "/docs/book.md", "Chunk 3.", line_start=11, line_end=15)
    provider = SnapshotAdjacencyProvider([c1, c2, c3])

    pkg = assemble_evidence(
        query="shared",
        hits=[make_passage(c1, score=0.9), make_passage(c3, score=0.8)],
        options=EvidenceOptions(max_budget=2000, max_passages_per_source=5, neighbor_window=1),
        adjacency=provider,
    )

    assert [item.passage_id for item in pkg.items] == ["c1", "c2", "c3"]
    assert pkg.items[1].anchor_passage_id == "c1"
    assert pkg.deduplicated_count == 1
    assert [(o.passage_id, o.reason) for o in pkg.omitted] == [("c2", "duplicate")]


def test_provenance_preserved_without_invented_fields() -> None:
    c1 = make_chunk("p1", "/docs/spec.md", "Spec text.", title="Spec", line_start=10, line_end=20)
    pkg = assemble_evidence(
        query="spec",
        hits=[make_passage(c1)],
        options=EvidenceOptions(max_budget=500),
        index_generation_id="sha256:gen123",
        retrieval_profile_id="sha256:prof456",
        source_revisions={"spec.md": "v2.1"},
    )

    assert pkg.index_generation_id == "sha256:gen123"
    assert pkg.retrieval_profile_id == "sha256:prof456"
    assert len(pkg.items) == 1
    item = pkg.items[0]
    assert item.passage_id == "p1"
    assert item.source_revision == "v2.1"
    assert item.citation == c1.citation
    assert item.section is None
    assert item.char_start is None
    assert item.char_end is None
    assert item.retrieval_rank == 1
    assert item.anchor_passage_id is None


def test_adjacency_rejects_ambiguous_same_page_pdf_chunks() -> None:
    # Two chunks on page 2 -> ambiguous same-page adjacency -> unsupported, no guessed neighbors.
    p1 = make_chunk("pdf1", "/docs/manual.pdf", "Page 1.", page=1)
    p2a = make_chunk("pdf2a", "/docs/manual.pdf", "Page 2 part A.", page=2)
    p2b = make_chunk("pdf2b", "/docs/manual.pdf", "Page 2 part B.", page=2)
    p3 = make_chunk("pdf3", "/docs/manual.pdf", "Page 3.", page=3)
    provider = SnapshotAdjacencyProvider([p1, p2a, p2b, p3])

    # Anchor on multi-chunk page 2
    lookup_anchor = provider.neighbors_for("pdf2a", window=1)
    assert lookup_anchor.supported is False
    assert lookup_anchor.neighbors == ()
    assert lookup_anchor.reason == "ambiguous_same_page_adjacency_issue_28"

    # Anchor on single-chunk page 1 stepping into multi-chunk page 2
    lookup_boundary = provider.neighbors_for("pdf1", window=1)
    assert lookup_boundary.supported is False
    assert lookup_boundary.neighbors == ()
    assert lookup_boundary.reason == "ambiguous_same_page_adjacency_issue_28"

    pkg = assemble_evidence(
        query="pdf",
        hits=[make_passage(p2a)],
        options=EvidenceOptions(max_budget=1000, neighbor_window=1),
        adjacency=provider,
    )
    assert pkg.adjacency_status == "unsupported"
    assert pkg.adjacency_note == "ambiguous_same_page_adjacency_issue_28"
    assert [item.passage_id for item in pkg.items] == ["pdf2a"]


def test_adjacency_single_chunk_per_page_pdf_allows_consecutive_and_stops_on_gap() -> None:
    p1 = make_chunk("pg1", "/docs/book.pdf", "Page 1.", page=1)
    p2 = make_chunk("pg2", "/docs/book.pdf", "Page 2.", page=2)
    p4 = make_chunk("pg4", "/docs/book.pdf", "Page 4 after gap.", page=4)
    provider = SnapshotAdjacencyProvider([p1, p2, p4])

    lookup = provider.neighbors_for("pg2", window=1)
    assert lookup.supported is True
    assert [(n.chunk.id, n.direction) for n in lookup.neighbors] == [("pg1", "neighbor_before")]


def test_adjacency_stops_on_line_gaps_and_rejects_identical_line_splits() -> None:
    # Gapped line ranges: lines 1-5 and lines 20-25 are NOT proven adjacent.
    g1 = make_chunk("g1", "/docs/gapped.md", "Early.", line_start=1, line_end=5)
    g2 = make_chunk("g2", "/docs/gapped.md", "Far away.", line_start=20, line_end=25)
    gapped_provider = SnapshotAdjacencyProvider([g1, g2])

    gap_lookup = gapped_provider.neighbors_for("g1", window=1)
    assert gap_lookup.supported is True
    assert gap_lookup.neighbors == ()

    # Identical line-range splits (e.g., long single line split into two chunks) -> ambiguous.
    i1 = make_chunk("i1", "/docs/longline.md", "Part A of line 5.", line_start=5, line_end=5)
    i2 = make_chunk("i2", "/docs/longline.md", "Part B of line 5.", line_start=5, line_end=5)
    identical_provider = SnapshotAdjacencyProvider([i1, i2])

    ident_lookup = identical_provider.neighbors_for("i1", window=1)
    assert ident_lookup.supported is False
    assert ident_lookup.neighbors == ()
    assert ident_lookup.reason == "ambiguous_line_coordinates_issue_28"


def test_adjacency_unsupported_html_no_provider_cross_source_and_partial() -> None:
    html_chunk = make_chunk("h1", "/docs/page.html", "HTML without coords.")
    line_a = make_chunk("la", "/docs/a.md", "Doc A line 1.", line_start=1, line_end=3)
    line_b = make_chunk("lb", "/docs/b.md", "Doc B line 4.", line_start=4, line_end=6)
    non_mono = make_chunk("lc", "/docs/b.md", "Doc B out of order.", line_start=1, line_end=2)
    provider = SnapshotAdjacencyProvider([html_chunk, line_a, line_b, non_mono])

    # HTML without verifiable coordinates -> unsupported
    html_lookup = provider.neighbors_for("h1", window=1)
    assert html_lookup.supported is False
    assert html_lookup.reason == "missing_verifiable_coordinates_issue_28"

    # Cross-source boundary never crossed
    cross_lookup = provider.neighbors_for("la", window=1)
    assert cross_lookup.supported is True
    assert cross_lookup.neighbors == ()

    # Non-monotonic coordinates stopped
    non_mono_lookup = provider.neighbors_for("lb", window=1)
    assert non_mono_lookup.supported is True
    assert non_mono_lookup.neighbors == ()

    # Mixed supported + unsupported primary hits -> partial
    partial_pkg = assemble_evidence(
        query="mixed",
        hits=[make_passage(line_a), make_passage(html_chunk)],
        options=EvidenceOptions(max_budget=1000, neighbor_window=1),
        adjacency=provider,
    )
    assert partial_pkg.adjacency_status == "partial"
    assert partial_pkg.adjacency_note == "missing_verifiable_coordinates_issue_28"

    # No adjacency provider when neighbor_window > 0 -> unsupported
    no_provider_pkg = assemble_evidence(
        query="no provider",
        hits=[make_passage(line_a)],
        options=EvidenceOptions(max_budget=1000, neighbor_window=1),
        adjacency=None,
    )
    assert no_provider_pkg.adjacency_status == "unsupported"
    assert no_provider_pkg.adjacency_note is not None


def test_source_filter_reapplied_to_hits_and_neighbors() -> None:
    allowed = make_chunk("a1", "/docs/allowed.md", "Allowed hit.", line_start=1, line_end=5)
    blocked_hit = make_chunk("b1", "/docs/other.md", "Other hit.", line_start=1, line_end=5)
    leaked_neighbor = make_chunk(
        "b2", "/docs/other.md", "Leaked neighbor.", line_start=6, line_end=10
    )
    fake_adj = FakeAdjacencyProvider(
        {
            "a1": NeighborLookup(
                neighbors=(
                    NeighborCandidate(
                        chunk=leaked_neighbor, direction="neighbor_after", distance=1
                    ),
                ),
                supported=True,
            )
        }
    )

    pkg = assemble_evidence(
        query="filter",
        hits=[make_passage(allowed), make_passage(blocked_hit)],
        options=EvidenceOptions(max_budget=1000, neighbor_window=1),
        adjacency=fake_adj,
        source_filter="ALLOWED",
    )

    assert [item.passage_id for item in pkg.items] == ["a1"]
    assert [(o.passage_id, o.reason) for o in pkg.omitted] == [
        ("b1", "source_filter"),
        ("b2", "source_filter"),
    ]


def test_empty_inputs_and_budget_exhausted_states() -> None:
    empty_pkg = assemble_evidence(
        query="nothing",
        hits=[],
        options=EvidenceOptions(max_budget=500),
    )
    assert empty_pkg.status == "no_matching_evidence"
    assert empty_pkg.message == NO_MATCHING_EVIDENCE_MESSAGE
    assert empty_pkg.budget_used == 0
    assert empty_pkg.truncated is False
    assert empty_pkg.adjacency_status == "not_requested"

    custom_empty = assemble_evidence(
        query="nothing",
        hits=[],
        options=EvidenceOptions(max_budget=500, neighbor_window=1),
        empty_message="Custom abstention.",
    )
    assert custom_empty.status == "no_matching_evidence"
    assert custom_empty.message == "Custom abstention."
    assert custom_empty.adjacency_status == "unsupported"

    big_chunk = make_chunk("big", "/docs/big.md", "Some text.", line_start=1, line_end=2)
    exhausted = assemble_evidence(
        query="tiny budget",
        hits=[make_passage(big_chunk)],
        options=EvidenceOptions(max_budget=ITEM_WRAPPER_OVERHEAD_UNITS, budget_units="chars"),
    )
    assert exhausted.status == "budget_exhausted"
    assert exhausted.message == BUDGET_EXHAUSTED_MESSAGE
    assert exhausted.items == []
    assert exhausted.budget_used == 0
    assert exhausted.truncated is True
    assert [(o.passage_id, o.reason) for o in exhausted.omitted] == [("big", "budget_exceeded")]


def test_oversized_primary_truncation_vs_disallowed_and_oversized_neighbor() -> None:
    long_text = "alpha beta gamma delta epsilon zeta eta theta"
    primary = make_chunk("p1", "/docs/long.md", long_text, title="T", line_start=1, line_end=5)
    neighbor = make_chunk(
        "p2",
        "/docs/long.md",
        "neighbor text that is definitely too long for remaining budget",
        title="T",
        line_start=6,
        line_end=10,
    )
    counter = FakeCounter(wrapper_cost=10, separator_cost=2)

    # Budget allows wrapper (10) + 18 chars -> "alpha beta gamma" (16 chars on word boundary)
    pkg_trunc = assemble_evidence(
        query="truncate",
        hits=[make_passage(primary)],
        options=EvidenceOptions(max_budget=28, allow_truncation=True),
        counter=counter,
    )
    assert pkg_trunc.status == "ok"
    assert pkg_trunc.truncated is True
    assert len(pkg_trunc.items) == 1
    item = pkg_trunc.items[0]
    assert item.selection_reason == "primary_hit_truncated"
    assert item.truncated is True
    assert item.text == "alpha beta gamma"
    assert item.original_chars == len(long_text)
    assert item.retained_chars == len("alpha beta gamma")
    assert item.budget_units_used == 10 + len("alpha beta gamma")
    assert pkg_trunc.budget_used == item.budget_units_used
    assert pkg_trunc.budget_used <= 28

    # No-whitespace CJK truncation falls back cleanly to Unicode codepoint prefix
    cjk_text = "日本語のテスト文字列です"
    cjk_chunk = make_chunk("cjk", "/docs/cjk.md", cjk_text, title="T", line_start=1, line_end=1)
    pkg_cjk = assemble_evidence(
        query="cjk",
        hits=[make_passage(cjk_chunk)],
        options=EvidenceOptions(max_budget=15, allow_truncation=True),
        counter=counter,
    )
    assert pkg_cjk.items[0].text == "日本語のテ"
    assert pkg_cjk.items[0].original_chars == len(cjk_text)
    assert pkg_cjk.items[0].retained_chars == 5

    # allow_truncation=False omits oversized primary cleanly
    pkg_no_trunc = assemble_evidence(
        query="no truncate",
        hits=[make_passage(primary)],
        options=EvidenceOptions(max_budget=28, allow_truncation=False),
        counter=counter,
    )
    assert pkg_no_trunc.status == "budget_exhausted"
    assert [(o.passage_id, o.reason) for o in pkg_no_trunc.omitted] == [("p1", "budget_exceeded")]

    # Oversized neighbor is never silently truncated; it is omitted with budget_exceeded
    short_primary = make_chunk("sp", "/docs/long.md", "short", title="T", line_start=1, line_end=5)
    provider = SnapshotAdjacencyProvider([short_primary, neighbor])
    pkg_neighbor = assemble_evidence(
        query="neighbor budget",
        hits=[make_passage(short_primary)],
        options=EvidenceOptions(max_budget=30, neighbor_window=1, allow_truncation=True),
        adjacency=provider,
        counter=counter,
    )
    assert [item.passage_id for item in pkg_neighbor.items] == ["sp"]
    assert pkg_neighbor.truncated is True
    assert [(o.passage_id, o.reason) for o in pkg_neighbor.omitted] == [("p2", "budget_exceeded")]


def test_stepping_from_unique_line_span_into_identical_line_split_is_ambiguous() -> None:
    c1 = make_chunk("c1", "/docs/longline.txt", "Intro lines", line_start=1, line_end=4)
    c2a = make_chunk("c2a", "/docs/longline.txt", "Long line first half", line_start=5, line_end=5)
    c2b = make_chunk("c2b", "/docs/longline.txt", "Long line second half", line_start=5, line_end=5)
    c3 = make_chunk("c3", "/docs/longline.txt", "Closing lines", line_start=6, line_end=10)
    provider = SnapshotAdjacencyProvider([c1, c2a, c2b, c3])

    forward = provider.neighbors_for("c1", window=1)
    assert forward.supported is False
    assert forward.reason == "ambiguous_line_coordinates_issue_28"
    assert forward.neighbors == ()

    backward = provider.neighbors_for("c3", window=1)
    assert backward.supported is False
    assert backward.reason == "ambiguous_line_coordinates_issue_28"
    assert backward.neighbors == ()


def test_distinct_chunks_sharing_identical_or_boundary_line_spans_are_preserved() -> None:
    part_a = make_chunk(
        "c2a", "/docs/longline.txt", "Long line first half alpha", line_start=5, line_end=5
    )
    part_b = make_chunk(
        "c2b", "/docs/longline.txt", "Long line second half beta", line_start=5, line_end=5
    )
    boundary_prev = make_chunk(
        "c1", "/docs/longline.txt", "Lines one through start of five", line_start=1, line_end=5
    )

    pkg_same_line = assemble_evidence(
        query="long line",
        hits=[make_passage(part_a), make_passage(part_b)],
        options=EvidenceOptions(max_budget=500, max_passages_per_source=5),
    )
    assert [item.passage_id for item in pkg_same_line.items] == ["c2a", "c2b"]
    assert pkg_same_line.deduplicated_count == 0

    pkg_boundary = assemble_evidence(
        query="boundary",
        hits=[make_passage(boundary_prev), make_passage(part_b)],
        options=EvidenceOptions(max_budget=500, max_passages_per_source=5),
    )
    assert [item.passage_id for item in pkg_boundary.items] == ["c1", "c2b"]
    assert pkg_boundary.deduplicated_count == 0

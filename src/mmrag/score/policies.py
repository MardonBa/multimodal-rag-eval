"""Relevance policies (DESIGN.md §7.1): does a chunk cover a gold evidence item?

Policies are pure, versioned functions of (chunk spans, gold item). Bump `version` whenever the
semantics change: each `run_metric` row records policy name and version.

Semantics shared by all policies
--------------------------------
* A span is on the gold's page when it has the same document and the same `page_no`.
  Document-level gold (`page_no is None`) matches any page of that document. A document-level
  chunk span (`page_no is None`) is treated as covering every page of its document.
* A *page-level* chunk span (no `bboxes`, no char offsets) covers its whole page: coverage 1.0.
* Gold coarser than the policy falls back to the gold's own granularity: `region` gold without
  boxes, and `span` gold without char offsets, are page matches. Document-level gold is always a
  document/page match.
* A chunk is "finer" than the policy when its geometry cannot be compared with the gold (for
  example a text chunk with char offsets but no boxes under `region`, or a boxed chunk under
  `span`). Such spans contribute nothing; only page-level spans and spans of the right
  granularity count. Spans of one chunk on the same page are unioned before measuring.

Coverage
--------
* `region`: coverage = area(U chunk boxes ∩ U gold boxes) / area(U gold boxes), the fraction of
  the *gold union* area that the chunk's region(s) cover. Overlapping gold boxes (several
  annotators) are counted once because both sides are unions. It is not IoU, so large chunks are
  not penalised. The chunk covers when coverage >= tau (default 0.5).
* `span`: coverage = |U chunk char intervals ∩ [gold.char_start, gold.char_end)| / len(gold),
  covering when >= tau. A gold span of length 0 falls back to a page match.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mmrag.interfaces.types import BBox, GoldItem, Locator

POLICY_NAMES: tuple[str, ...] = ("page", "region", "span")
_EPS = 1e-9


def _on_page(span: Locator, gold: Locator) -> bool:
    return span.document == gold.document and (
        gold.page_no is None or span.page_no is None or span.page_no == gold.page_no
    )


def _is_page_level(span: Locator) -> bool:
    return span.char_start is None and not span.bboxes


def union_area(boxes: Sequence[BBox]) -> float:
    """Area of the union of `boxes`."""
    return union_coverage(boxes, boxes, _area_only=True)


def union_coverage(
    gold_boxes: Sequence[BBox], chunk_boxes: Sequence[BBox], *, _area_only: bool = False
) -> float:
    """Fraction of the area of U(gold_boxes) that lies inside U(chunk_boxes).

    Exact: boxes are rasterised onto the grid formed by all their edges. Returns 0.0 when the
    gold union has no area.
    """
    boxes = [
        (min(a, c), min(b, d), max(a, c), max(b, d)) for a, b, c, d in (*gold_boxes, *chunk_boxes)
    ]
    xs = np.unique(np.array([v for box in boxes for v in (box[0], box[2])], dtype=np.float64))
    ys = np.unique(np.array([v for box in boxes for v in (box[1], box[3])], dtype=np.float64))
    area = np.outer(np.diff(xs), np.diff(ys))

    def mask(group: Sequence[BBox]) -> Any:
        m = np.zeros(area.shape, dtype=bool)
        for a, b, c, d in group:
            x0, x1 = np.searchsorted(xs, [min(a, c), max(a, c)])
            y0, y1 = np.searchsorted(ys, [min(b, d), max(b, d)])
            m[x0:x1, y0:y1] = True
        return m

    gold_mask = mask(gold_boxes)
    gold_area = float(area[gold_mask].sum())
    if _area_only:
        return gold_area
    if gold_area <= 0.0:
        return 0.0
    return float(area[gold_mask & mask(chunk_boxes)].sum()) / gold_area


def interval_coverage(gold: tuple[int, int], intervals: Sequence[tuple[int, int]]) -> float:
    """Fraction of [gold[0], gold[1]) covered by the union of `intervals`."""
    length = gold[1] - gold[0]
    if length <= 0:
        return 0.0
    covered = 0
    cursor = gold[0]
    for start, end in sorted(intervals):
        start, end = max(start, cursor), min(end, gold[1])
        if end > start:
            covered += end - start
            cursor = end
    return covered / length


class _PolicyBase:
    _name = "base"
    _version = "1"

    def __init__(self, tau: float = 0.5) -> None:
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {tau}")
        self.tau = tau

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def params(self) -> Mapping[str, Any]:
        return {"tau": self.tau}


class PagePolicy(_PolicyBase):
    """Same document and page (document-level gold: same document)."""

    _name = "page"

    def covers(self, chunk_spans: Sequence[Locator], gold: GoldItem) -> bool:
        g = gold.locator
        return any(_on_page(s, g) for s in chunk_spans)

    @property
    def params(self) -> Mapping[str, Any]:
        return {}


class RegionPolicy(_PolicyBase):
    """Coverage of the union of gold boxes by the chunk's boxes on that page is >= tau."""

    _name = "region"

    def covers(self, chunk_spans: Sequence[Locator], gold: GoldItem) -> bool:
        g = gold.locator
        on_page = [s for s in chunk_spans if _on_page(s, g)]
        if not on_page:
            return False
        if not g.bboxes or g.page_no is None:
            return True
        boxes: list[BBox] = []
        for s in on_page:
            if _is_page_level(s):
                return True
            if s.bboxes:
                boxes.extend(s.bboxes)
        if not boxes:
            return False
        if union_area(g.bboxes) <= 0.0:
            return True  # zero-area gold: fall back to a page match
        return union_coverage(g.bboxes, boxes) >= self.tau - _EPS


class SpanPolicy(_PolicyBase):
    """Char overlap with the gold span, as a fraction of the gold length, is >= tau."""

    _name = "span"

    def covers(self, chunk_spans: Sequence[Locator], gold: GoldItem) -> bool:
        g = gold.locator
        on_page = [s for s in chunk_spans if _on_page(s, g)]
        if not on_page:
            return False
        if g.char_start is None or g.char_end is None or g.page_no is None:
            return True
        if g.char_end <= g.char_start:
            return True  # empty gold span: fall back to a page match
        intervals: list[tuple[int, int]] = []
        for s in on_page:
            if _is_page_level(s):
                return True
            if s.char_start is not None and s.char_end is not None:
                intervals.append((s.char_start, s.char_end))
        if not intervals:
            return False
        return interval_coverage((g.char_start, g.char_end), intervals) >= self.tau - _EPS


def get_policy(name: str, tau: float = 0.5) -> PagePolicy | RegionPolicy | SpanPolicy:
    if name == "page":
        return PagePolicy(tau)
    if name == "region":
        return RegionPolicy(tau)
    if name == "span":
        return SpanPolicy(tau)
    raise ValueError(f"unknown relevance policy {name!r}; choose from {POLICY_NAMES}")

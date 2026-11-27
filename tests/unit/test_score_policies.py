"""Golden cases for the relevance policies (docs/DESIGN.md §7.1)."""

from __future__ import annotations

import pytest

from mmrag.interfaces.protocols import RelevancePolicy
from mmrag.interfaces.types import GoldItem, Locator
from mmrag.score import PagePolicy, RegionPolicy, SpanPolicy, get_policy
from mmrag.score.policies import interval_coverage, union_area, union_coverage


def gold(page: int | None = 1, *, doc: str = "d", **kw: object) -> GoldItem:
    return GoldItem(Locator(doc, page, **kw), 1)  # type: ignore[arg-type]


def chunk(page: int | None = 1, *, doc: str = "d", **kw: object) -> Locator:
    return Locator(doc, page, **kw)  # type: ignore[arg-type]


def test_policies_satisfy_protocol() -> None:
    for name in ("page", "region", "span"):
        p = get_policy(name)
        assert isinstance(p, RelevancePolicy)
        assert p.name == name and p.version == "1"
    with pytest.raises(ValueError):
        get_policy("nope")
    with pytest.raises(ValueError):
        get_policy("region", tau=0.0)


def test_page_policy() -> None:
    p = PagePolicy()
    assert p.covers([chunk(1)], gold(1))
    assert not p.covers([chunk(2)], gold(1))
    assert not p.covers([chunk(1, doc="other")], gold(1))
    assert p.covers([chunk(7)], gold(None))  # document-level gold matches any page
    assert p.covers([chunk(None)], gold(3))  # document-level chunk covers every page
    assert p.covers([chunk(2), chunk(1)], gold(1))  # any span
    assert not p.covers([], gold(1))


def test_union_geometry() -> None:
    assert union_area([(0, 0, 0.5, 0.5), (0.25, 0, 0.75, 0.5)]) == pytest.approx(0.375)
    assert union_area([(0, 0, 0, 1)]) == 0.0
    assert union_coverage([(0, 0, 1, 0.5)], [(0, 0, 1, 0.25)]) == pytest.approx(0.5)
    assert union_coverage([(0, 0, 0.5, 0.5)], [(0.6, 0.6, 0.9, 0.9)]) == 0.0


def test_region_threshold_boundary() -> None:
    p = RegionPolicy(tau=0.5)
    g = gold(1, bboxes=((0, 0, 1, 0.5),))
    assert p.covers([chunk(1, bboxes=((0, 0, 1, 0.25),))], g)  # exactly 0.5
    assert not p.covers([chunk(1, bboxes=((0, 0, 1, 0.2),))], g)  # 0.4
    assert not p.covers([chunk(2, bboxes=((0, 0, 1, 0.5),))], g)  # wrong page
    assert RegionPolicy(tau=0.9).covers([chunk(1, bboxes=((0, 0, 1, 0.5),))], g)
    assert not RegionPolicy(tau=0.9).covers([chunk(1, bboxes=((0, 0, 1, 0.4),))], g)


def test_region_is_coverage_of_gold_not_iou() -> None:
    p = RegionPolicy()
    g = gold(1, bboxes=((0.4, 0.4, 0.6, 0.6),))
    big = chunk(1, bboxes=((0, 0, 1, 1),))  # IoU would be 0.04; gold coverage is 1.0
    assert p.covers([big], g)


def test_region_union_over_overlapping_gold_boxes() -> None:
    # Two annotators' boxes overlap: union area 0.75 * 0.5 = 0.375, not 0.5.
    g = gold(1, bboxes=((0, 0, 0.5, 0.5), (0.25, 0, 0.75, 0.5)))
    p = RegionPolicy()
    # Chunk covers x in [0, .5]: 0.25 / 0.375 = 0.667 -> covers.
    assert p.covers([chunk(1, bboxes=((0, 0, 0.5, 0.5),))], g)
    # Chunk covers x in [.5, .75]: 0.125 / 0.375 = 0.333 -> does not. (Summing per-box overlaps
    # against the summed gold area would give a different, wrong answer.)
    assert not p.covers([chunk(1, bboxes=((0.5, 0, 0.75, 0.5),))], g)


def test_region_chunk_boxes_are_unioned_across_spans() -> None:
    g = gold(1, bboxes=((0, 0, 1, 1),))
    top = chunk(1, bboxes=((0, 0, 1, 0.25),))
    mid = chunk(1, bboxes=((0, 0.25, 1, 0.5),))
    p = RegionPolicy()
    assert not p.covers([top], g) and not p.covers([mid], g)
    assert p.covers([top, mid], g)


def test_region_fallbacks() -> None:
    p = RegionPolicy()
    # Gold without boxes falls back to a page match, even for a char-only chunk.
    assert p.covers([chunk(1, char_start=0, char_end=5)], gold(1))
    assert not p.covers([chunk(2, char_start=0, char_end=5)], gold(1))
    # Document-level gold: any page of the document.
    assert p.covers([chunk(4)], gold(None))
    # A page-level chunk covers the whole page, so it covers any boxed gold.
    boxed = gold(1, bboxes=((0.1, 0.1, 0.2, 0.2),))
    assert p.covers([chunk(1)], boxed)
    # A char-only chunk has no geometry, so it cannot cover boxed gold.
    assert not p.covers([chunk(1, char_start=0, char_end=5)], boxed)
    # Zero-area gold boxes fall back to a page match.
    assert p.covers(
        [chunk(1, bboxes=((0.5, 0.5, 0.6, 0.6),))], gold(1, bboxes=((0.1, 0.1, 0.1, 0.9),))
    )


def test_span_policy() -> None:
    p = SpanPolicy()
    g = gold(1, char_start=10, char_end=20)
    assert p.covers([chunk(1, char_start=0, char_end=15)], g)  # 5/10 = 0.5
    assert not p.covers([chunk(1, char_start=0, char_end=14)], g)  # 0.4
    assert not p.covers([chunk(2, char_start=0, char_end=30)], g)  # wrong page
    # Chunk spans of one chunk are unioned: [10,13) + [12,16) -> 6 chars.
    assert p.covers([chunk(1, char_start=10, char_end=13), chunk(1, char_start=12, char_end=16)], g)
    assert not p.covers(
        [chunk(1, char_start=10, char_end=12), chunk(1, char_start=10, char_end=13)], g
    )
    assert p.covers([chunk(1)], g)  # page-level chunk covers the page


def test_span_fallbacks() -> None:
    p = SpanPolicy()
    assert p.covers([chunk(1, char_start=500, char_end=600)], gold(1))  # page-level gold
    assert p.covers([chunk(1)], gold(None))
    # Boxed gold without chars under span is a page match.
    assert p.covers([chunk(1, bboxes=((0, 0, 0.1, 0.1),))], gold(1, bboxes=((0.5, 0.5, 1, 1),)))
    # Empty gold span falls back to the page.
    assert p.covers([chunk(1, char_start=0, char_end=2)], gold(1, char_start=5, char_end=5))
    # A boxed chunk has no char geometry.
    assert not p.covers([chunk(1, bboxes=((0, 0, 1, 1),))], gold(1, char_start=0, char_end=10))


def test_interval_coverage() -> None:
    assert interval_coverage((0, 10), [(0, 4), (2, 6), (8, 12)]) == pytest.approx(0.8)
    assert interval_coverage((0, 0), [(0, 5)]) == 0.0

"""Category-coverage aware terminal ranking planner for repair spare-part bundles.

The planner keeps the single most relevant part at position 1, bounds how many
slots one category may occupy inside the front page, guarantees that every
category explicitly requested by the pilot gets a front-page representative
when one exists, and returns the displaced parts as ranked alternates.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Sequence

from drone_part_recall.part_channel_merger.contracts import CategoryCoverageEntry

# Query vocabulary that maps free-text repair terms to the catalog categories.
CATEGORY_KEYWORD_LEXICON: dict[str, tuple[str, ...]] = {
    "nozzle": ("喷头", "喷嘴", "雾化", "喷淋", "nozzle", "sprinkler"),
    "esc": ("电调", "调速", "无刷电调", "esc", "speed controller"),
    "blade": ("桨叶", "螺旋桨", "桨", "blade", "propeller", "prop"),
    "pump": ("药泵", "水泵", "叶轮", "泵", "pump", "impeller"),
    "mod_kit": ("改装", "改件", "增程", "药箱", "套件", "mod", "kit", "range extender"),
}


def infer_requested_categories(query_text: str) -> tuple[str, ...]:
    """Infer the categories a pilot intends to assemble from free-text repair terms."""
    text = (query_text or "").lower()
    if not text:
        return ()
    found: list[str] = []
    for category, terms in CATEGORY_KEYWORD_LEXICON.items():
        if any(term.lower() in text for term in terms):
            found.append(category)
    return tuple(found)


@dataclass(frozen=True)
class CoveragePlan:
    """Ordered indices into the raw relevance ordering produced by the caller."""

    front_indices: tuple[int, ...] = ()
    alternate_indices: tuple[int, ...] = ()
    displaced_indices: tuple[int, ...] = ()
    uncovered_requested: tuple[str, ...] = ()
    category_summary: tuple[CategoryCoverageEntry, ...] = field(default_factory=tuple)
    front_size: int = 0
    category_cap: int = 1

    @property
    def final_indices(self) -> tuple[int, ...]:
        return self.front_indices + self.alternate_indices


def plan_category_coverage(
    ordered: Sequence[tuple[str, str]],
    front_size: int | None,
    requested_categories: Sequence[str] = (),
    max_category_share: float = 0.5,
) -> CoveragePlan:
    """Plan a coverage-aware terminal ordering over an already relevance-sorted list.

    Args:
        ordered: ``(sku, category)`` pairs in descending relevance order.
        front_size: length of the primary terminal page (``None``/``<=0`` = whole list).
        requested_categories: categories the pilot asked for; each gets a front slot
            when a candidate of that category exists.
        max_category_share: per-category ceiling inside the front page.
    """
    if not (0.0 < max_category_share <= 1.0):
        raise ValueError("max_category_share must lie in (0.0, 1.0]")
    if not ordered:
        return CoveragePlan()

    total = len(ordered)
    target_front = total if front_size is None or front_size <= 0 else min(front_size, total)
    cap = max(1, int(math.floor(target_front * max_category_share)))
    categories = [category for _, category in ordered]
    present = set(categories)

    # The most relevant single part is always shown first.
    selected: list[int] = [0]
    selected_categories = {categories[0]}
    counts: Counter[str] = Counter({categories[0]: 1})
    used = {0}

    targets = [cat for cat in requested_categories if cat in present]
    first_occurrence = {cat: categories.index(cat) for cat in targets}
    targets.sort(key=lambda cat: first_occurrence[cat])

    # Reserve one front slot for each requested category that is not represented yet.
    for cat in targets:
        if len(selected) >= target_front:
            break
        if cat in selected_categories:
            continue
        idx = next(
            (i for i, c in enumerate(categories) if c == cat and i not in used),
            None,
        )
        if idx is None:
            continue
        selected.append(idx)
        used.add(idx)
        selected_categories.add(cat)
        counts[cat] += 1

    # Fill the remaining front slots from the relevance order under the category cap;
    # if the cap cannot be satisfied any more, fall back to plain relevance order.
    while len(selected) < target_front:
        pick: int | None = None
        for idx, cat in enumerate(categories):
            if idx in used or counts.get(cat, 0) >= cap:
                continue
            pick = idx
            break
        if pick is None:
            pick = next(idx for idx in range(total) if idx not in used)
        selected.append(pick)
        used.add(pick)
        selected_categories.add(categories[pick])
        counts[categories[pick]] += 1

    front = tuple(sorted(selected))
    alternates = tuple(idx for idx in range(total) if idx not in used)
    front_max = front[-1] if front else -1
    displaced = tuple(idx for idx in alternates if idx < front_max)
    uncovered = tuple(cat for cat in requested_categories if cat not in selected_categories)

    summary_rows: list[CategoryCoverageEntry] = []
    front_counts = Counter(categories[idx] for idx in front)
    total_counts = Counter(categories)
    requested_set = set(requested_categories)
    for cat in sorted(present, key=lambda c: (-front_counts.get(c, 0), c)):
        summary_rows.append(
            CategoryCoverageEntry(
                category=cat,
                front_count=front_counts.get(cat, 0),
                total_count=total_counts[cat],
                requested=cat in requested_set,
                share=float(front_counts.get(cat, 0)) / float(len(front)),
            )
        )

    return CoveragePlan(
        front_indices=front,
        alternate_indices=alternates,
        displaced_indices=displaced,
        uncovered_requested=uncovered,
        category_summary=tuple(summary_rows),
        front_size=len(front),
        category_cap=cap,
    )

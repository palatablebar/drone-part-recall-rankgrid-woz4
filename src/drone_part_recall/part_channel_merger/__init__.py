"""M3: Multi-channel recall rank/quantile fusion with scale invariance and cache invalidation."""

from __future__ import annotations

from drone_part_recall.part_channel_merger.contracts import (
    CategoryCoverageSnapshot,
    ChannelCandidate,
    MergedPartCandidate,
    MergedRecallResult,
    MergerConfig,
)
from drone_part_recall.part_channel_merger.service import PartChannelMergerService

__all__ = [
    "CategoryCoverageSnapshot",
    "ChannelCandidate",
    "MergedPartCandidate",
    "MergedRecallResult",
    "MergerConfig",
    "PartChannelMergerService",
]

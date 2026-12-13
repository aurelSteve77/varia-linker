"""Schema-linking metrics."""

from __future__ import annotations

from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], positives: set[str] | frozenset[str], k: int) -> float:
    if not positives:
        return 1.0
    return len(set(ranked[:k]) & positives) / len(positives)

"""Batch-Aware & Permission-Isolated Semantic Cache.

Financial Enterprise Safety Rules for Caching:
  1. Strict RLS isolation: cache key includes canonicalized authorized_org_ids tuple,
     so a Branch Head NEVER receives cached results produced for HQ Exec.
  2. ETL Batch invalidation: cache key includes `batch_id` (e.g., BATCH_20261207_T1);
     as soon as nightly T-1 ETL completes, old entries automatically miss.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.config import settings
from app.models import ChatResponse
from app.semantic.hub import _tokenize_zh_en


@dataclass
class _CacheEntry:
    query_text: str
    tokens: Counter
    response: ChatResponse


class PermissionAwareSemanticCache:
    """Two-level cache (exact + cosine semantic match) partitioned by (batch_id, rls_scope)."""

    def __init__(self, threshold: float = settings.semantic_cache_threshold):
        self.threshold = threshold
        self._store: Dict[Tuple[str, Tuple[str, ...]], List[_CacheEntry]] = {}

    @staticmethod
    def _cosine(c1: Counter, c2: Counter) -> float:
        shared = set(c1) & set(c2)
        if not shared:
            return 0.0
        dot = sum(c1[k] * c2[k] for k in shared)
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        return dot / (n1 * n2) if n1 and n2 else 0.0

    def get(
        self, query_text: str, batch_id: str, rls_orgs: List[str]
    ) -> Optional[Tuple[ChatResponse, float]]:
        partition = (batch_id, tuple(sorted(rls_orgs)))
        entries = self._store.get(partition)
        if not entries:
            return None

        q_counter = Counter(_tokenize_zh_en(query_text))
        best_entry: Optional[_CacheEntry] = None
        best_sim = 0.0
        for entry in entries:
            if entry.query_text == query_text:
                return entry.response.model_copy(deep=True), 1.0
            sim = self._cosine(q_counter, entry.tokens)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry and best_sim >= self.threshold:
            return best_entry.response.model_copy(deep=True), round(best_sim, 4)
        return None

    def put(
        self, query_text: str, batch_id: str, rls_orgs: List[str], response: ChatResponse
    ) -> None:
        partition = (batch_id, tuple(sorted(rls_orgs)))
        entries = self._store.setdefault(partition, [])
        entries.append(
            _CacheEntry(
                query_text=query_text,
                tokens=Counter(_tokenize_zh_en(query_text)),
                response=response.model_copy(deep=True),
            )
        )

    def clear(self) -> None:
        self._store.clear()

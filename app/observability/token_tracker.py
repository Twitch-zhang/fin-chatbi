"""Full-Link Token Consumption, Saved-Token Accounting & Cost Estimator.

Tracks:
  1. Actual `prompt_tokens`, `completion_tokens`, and `cached_tokens` from live OpenAI/Qwen/DeepSeek
     responses, OR accurate mixed CJK/ASCII BPE estimation in deterministic offline mode.
  2. Tiered breakdown: `small_model_tokens` (NLU/Routing) vs `large_model_tokens` (SQL/PTC/Report).
  3. Quantified Token Savings (`saved_tokens` & `saving_pct`) across 4 enterprise optimizations:
     - Deferred MCP Tool Schema Loading
     - Fine-grained Column Schema Pruning & Dirty History Cleaning
     - PTC Sandbox In-Memory Processing / Large Observation Offloading
     - Semantic Cache Hits (100% LLM token bypass)
  4. Estimated RMB cost based on enterprise token pricing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


def estimate_tokens(text: str) -> int:
    """Accurate BPE approximation for mixed Chinese (~0.65 tok/char) & English/SQL/JSON (~0.28 tok/char)."""
    if not text:
        return 0
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_count = max(0, len(text) - cjk_count)
    est = int(round(cjk_count * 0.68 + other_count * 0.28))
    return max(1, est)


def chars_to_tokens(char_count: int) -> int:
    if char_count <= 0:
        return 0
    return max(1, int(round(char_count * 0.38)))


@dataclass
class LLMCallTokenRecord:
    stage: str
    model_tier: str  # "small" | "large"
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0


@dataclass
class RequestTokenTracker:
    """Per-request token consumption & context-saving ledger."""

    # Pricing defaults (CNY per 1,000 tokens: Small 7B ~0.0005, Large 72B ~0.004 input / 0.012 output)
    small_price_per_1k: float = 0.0005
    large_in_price_per_1k: float = 0.0040
    large_out_price_per_1k: float = 0.0120

    calls: List[LLMCallTokenRecord] = field(default_factory=list)
    saved_by_deferred_mcp: int = 0
    saved_by_schema_pruning: int = 0
    saved_by_history_cleaning: int = 0
    saved_by_ptc_offloading: int = 0
    saved_by_semantic_cache: int = 0

    def record_llm_call(
        self,
        stage: str,
        model_tier: str,
        prompt_text: str = "",
        completion_text: str = "",
        exact_prompt_tokens: int | None = None,
        exact_completion_tokens: int | None = None,
        cached_tokens: int = 0,
    ) -> None:
        p_tok = exact_prompt_tokens if exact_prompt_tokens is not None else estimate_tokens(prompt_text)
        c_tok = exact_completion_tokens if exact_completion_tokens is not None else estimate_tokens(completion_text)
        self.calls.append(
            LLMCallTokenRecord(
                stage=stage,
                model_tier=model_tier,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cached_tokens=cached_tokens,
            )
        )

    def add_saved_chars(self, source: str, char_count: int) -> None:
        toks = chars_to_tokens(char_count)
        if toks <= 0:
            return
        if source == "deferred_mcp":
            self.saved_by_deferred_mcp += toks
        elif source == "schema_pruning":
            self.saved_by_schema_pruning += toks
        elif source == "history_cleaning":
            self.saved_by_history_cleaning += toks
        elif source == "ptc_offloading":
            self.saved_by_ptc_offloading += toks
        elif source == "semantic_cache":
            self.saved_by_semantic_cache += toks

    def summary(self) -> Dict[str, int | float | Dict[str, int]]:
        prompt_total = sum(c.prompt_tokens for c in self.calls)
        comp_total = sum(c.completion_tokens for c in self.calls)
        cached_total = sum(c.cached_tokens for c in self.calls)
        small_total = sum(c.prompt_tokens + c.completion_tokens for c in self.calls if c.model_tier == "small")
        large_in = sum(c.prompt_tokens for c in self.calls if c.model_tier == "large")
        large_out = sum(c.completion_tokens for c in self.calls if c.model_tier == "large")
        large_total = large_in + large_out

        actual_total = prompt_total + comp_total
        saved_total = (
            self.saved_by_deferred_mcp
            + self.saved_by_schema_pruning
            + self.saved_by_history_cleaning
            + self.saved_by_ptc_offloading
            + self.saved_by_semantic_cache
        )
        baseline_without_opt = actual_total + saved_total
        saving_pct = round((saved_total / baseline_without_opt * 100.0), 1) if baseline_without_opt > 0 else 0.0

        cost_cny = (
            (small_total / 1000.0) * self.small_price_per_1k
            + (large_in / 1000.0) * self.large_in_price_per_1k
            + (large_out / 1000.0) * self.large_out_price_per_1k
        )

        return {
            "prompt_tokens": prompt_total,
            "completion_tokens": comp_total,
            "cached_tokens": cached_total,
            "total_tokens": actual_total,
            "small_model_tokens": small_total,
            "large_model_tokens": large_total,
            "saved_tokens": saved_total,
            "token_saving_pct": saving_pct,
            "estimated_cost_cny": round(cost_cny, 6),
            "savings_breakdown": {
                "deferred_mcp_schema": self.saved_by_deferred_mcp,
                "column_schema_pruning": self.saved_by_schema_pruning,
                "dirty_history_cleaning": self.saved_by_history_cleaning,
                "ptc_sandbox_offloading": self.saved_by_ptc_offloading,
                "semantic_cache_bypass": self.saved_by_semantic_cache,
            },
        }

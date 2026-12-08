"""Enterprise Context Engineering & Invalid Information Cleaner.

Eliminates Context Rot and cuts redundant input tokens across 3 dimensions:
  1. Fine-Grained Column-Level Schema Pruning (`prune_table_columns`):
     Scores every column against the user query, retaining only mandatory structural keys
     (PK / org_id / partition date) + Top-K semantically relevant columns, dropping irrelevant
     wide-table noise columns and tracking exact pruned character/token savings.
  2. Dirty Multi-Turn History Cleaning & Sliding-Window Compaction (`clean_conversation_history`):
     - Drops failed/error turns, security-rejected turns, unconfirmed clarification turns,
       and empty greetings so poisoned/noisy turns never pollute downstream prompts.
     - Compacts older turns beyond `keep_recent_turns` into a 1-line structured slot digest,
       discarding verbose historical prose tables.
  3. Large Observation Offloading (`offload_large_result`):
     When a query returns > `preview_rows` records, offloads the full dataset out of LLM prompt
     context and constructs a compact Statistical Profile (row count + numeric min/max/sum/mean
     + Top-5 preview rows).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from app.models import ConversationTurn
from app.semantic.hub import TableMetadata, _tokenize_zh_en


MANDATORY_STRUCTURAL_COLS = {
    "org_id", "branch_id", "branch_name", "org_name", "biz_date", "month_id", "cust_id"
}

NOISE_MARKERS = (
    "【安全合规拦截】",
    "查询执行异常",
    "抱歉，当前问题超出已治理",
    "请先确认以下口径选项",
)


@dataclass
class CleaningReport:
    dropped_dirty_turns: int = 0
    compacted_old_turns: int = 0
    pruned_schema_columns: int = 0
    offloaded_result_rows: int = 0
    saved_chars_history: int = 0
    saved_chars_schema: int = 0
    saved_chars_offload: int = 0

    @property
    def total_saved_chars(self) -> int:
        return self.saved_chars_history + self.saved_chars_schema + self.saved_chars_offload


class ContextCleaner:
    """Deterministic invalid-context cleaner, schema pruner, and observation offloader."""

    @staticmethod
    def clean_conversation_history(
        history: List[ConversationTurn], keep_recent_pairs: int = 2
    ) -> Tuple[List[ConversationTurn], int, int, int]:
        """Strip invalid/rejected/error turns and compact older turns into compact slot digests.

        Returns: (cleaned_turns, dropped_dirty_count, compacted_count, saved_chars)
        """
        if not history:
            return [], 0, 0, 0

        raw_chars = sum(len(t.content) + len(json.dumps(t.resolved_slots or {}, ensure_ascii=False)) for t in history)

        # Pair up (user, assistant) turns and filter out dirty/rejected/error pairs
        valid_turns: List[ConversationTurn] = []
        dropped = 0
        i = 0
        n = len(history)
        while i < n:
            curr = history[i]
            nxt = history[i + 1] if (i + 1 < n and history[i + 1].role == "assistant") else None

            if nxt is not None:
                is_dirty = any(m in nxt.content for m in NOISE_MARKERS) or not curr.content.strip()
                if is_dirty:
                    dropped += 2
                else:
                    valid_turns.extend([curr, nxt])
                i += 2
            else:
                if not curr.content.strip() or any(m in curr.content for m in NOISE_MARKERS):
                    dropped += 1
                else:
                    valid_turns.append(curr)
                i += 1

        # Sliding-window compaction: keep last `keep_recent_pairs * 2` turns intact, compact older ones
        keep_count = keep_recent_pairs * 2
        compacted_cnt = 0
        if len(valid_turns) > keep_count:
            older = valid_turns[:-keep_count]
            recent = valid_turns[-keep_count:]
            digest_parts: List[str] = []
            merged_slots: Dict[str, Any] = {}
            for t in older:
                compacted_cnt += 1
                if t.resolved_slots:
                    for sk in ("metrics", "org_ids", "org_names", "business_line", "start_date", "end_date", "metric_caliber"):
                        if t.resolved_slots.get(sk):
                            merged_slots[sk] = t.resolved_slots[sk]
            if merged_slots:
                digest_str = f"[早期历史结构化槽位摘要] {json.dumps(merged_slots, ensure_ascii=False)}"
                compacted_turn = ConversationTurn(
                    role="assistant", content=digest_str, resolved_slots=merged_slots
                )
                final_turns = [compacted_turn] + recent
            else:
                final_turns = recent
        else:
            final_turns = valid_turns

        clean_chars = sum(
            len(t.content) + len(json.dumps(t.resolved_slots or {}, ensure_ascii=False))
            for t in final_turns
        )
        saved_chars = max(0, raw_chars - clean_chars)
        return final_turns, dropped, compacted_cnt, saved_chars

    @staticmethod
    def prune_table_columns(
        query: str,
        tmeta: TableMetadata,
        allow_pii_masked: bool = False,
        max_relevant_cols: int = 5,
    ) -> Tuple[Dict[str, str], int, int]:
        """Fine-grained column-level Schema Pruning.

        Returns: (kept_columns_dict, pruned_col_count, saved_chars)
        """
        candidate_cols = {
            c: desc
            for c, desc in tmeta.columns.items()
            if (allow_pii_masked or c not in tmeta.pii_columns)
        }
        full_text = "\n".join(f"  - {c}: {d}" for c, d in candidate_cols.items())

        q_tokens = set(_tokenize_zh_en(query))
        scored_optional: List[Tuple[int, str]] = []
        kept: Dict[str, str] = {}

        for col, desc in candidate_cols.items():
            if col in MANDATORY_STRUCTURAL_COLS or (allow_pii_masked and col in tmeta.pii_columns):
                kept[col] = desc
            else:
                col_tokens = set(_tokenize_zh_en(f"{col} {desc}"))
                overlap = len(q_tokens & col_tokens)
                scored_optional.append((overlap, col))

        scored_optional.sort(key=lambda x: (-x[0], x[1]))
        for _, col in scored_optional[:max_relevant_cols]:
            kept[col] = candidate_cols[col]

        pruned_text = "\n".join(f"  - {c}: {d}" for c, d in kept.items())
        pruned_count = max(0, len(candidate_cols) - len(kept))
        saved_chars = max(0, len(full_text) - len(pruned_text))
        return kept, pruned_count, saved_chars

    @staticmethod
    def offload_large_result(
        rows: List[Dict[str, Any]], preview_limit: int = 5
    ) -> Tuple[Dict[str, Any], int, int]:
        """Offload large query results from LLM prompt context into a compact statistical summary.

        Returns: (compact_summary_dict, offloaded_row_count, saved_chars)
        """
        full_json = json.dumps(rows, ensure_ascii=False, default=str)
        if len(rows) <= preview_limit:
            return {"row_count": len(rows), "preview": rows}, 0, 0

        numeric_stats: Dict[str, Dict[str, float]] = {}
        keys = list(rows[0].keys())
        for k in keys:
            vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
            if vals:
                numeric_stats[k] = {
                    "min": round(min(vals), 2),
                    "max": round(max(vals), 2),
                    "mean": round(sum(vals) / len(vals), 2),
                    "sum": round(sum(vals), 2),
                }

        compact = {
            "total_row_count": len(rows),
            "offloaded_note": f"已将全量 {len(rows)} 行明细卸载至前端/沙箱句柄，仅向模型展示前 {preview_limit} 行及数值列统计画像",
            "numeric_profile": numeric_stats,
            "top_preview": rows[:preview_limit],
        }
        compact_json = json.dumps(compact, ensure_ascii=False, default=str)
        saved_chars = max(0, len(full_json) - len(compact_json))
        return compact, len(rows) - preview_limit, saved_chars

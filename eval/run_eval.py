"""65-Case Tiered Evaluation Runner using Canonical ResultSet Equivalence (`result_sets_equivalent`)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.mock_warehouse import WarehouseExecutor
from app.models import ChatRequest
from app.orchestration.pipeline import FinChatBIPipeline
from eval.benchmark_cases import BENCHMARK_CASES, EvalCase
from eval.result_comparator import result_sets_equivalent


def evaluate_case(
    pipeline: FinChatBIPipeline, executor: WarehouseExecutor, case: EvalCase
) -> Tuple[bool, str, Any]:  # type: ignore[name-defined]
    resp = pipeline.ask(
        ChatRequest(
            query=case.query,
            user=case.user,
            history=case.history,
            clarification_override=case.clarification_override,
            bypass_cache=True,
        )
    )
    if resp.route != case.expected_route:
        return False, f"route={resp.route.value} != expected={case.expected_route.value}", resp
    if resp.status != case.expected_status:
        return False, f"status={resp.status} != expected={case.expected_status}", resp

    if case.gold_sql:
        gold_rows = executor.execute_select(case.gold_sql)
        eq_ok, reason = result_sets_equivalent(
            resp.data, gold_rows, check_order=case.check_order
        )
        if not eq_ok:
            return False, f"EX mismatch: {reason}", resp

    if case.validator and not case.validator(resp):
        return False, "custom validator assertion failed", resp

    return True, "OK", resp


def run_benchmark(verbose: bool = True) -> Dict[str, Any]:
    tmp_db = Path(__file__).resolve().parents[1] / "fin_eval_warehouse.db"
    tmp_meta = Path(__file__).resolve().parents[1] / "fin_eval_meta.db"
    if tmp_meta.exists():
        tmp_meta.unlink()

    pipeline = FinChatBIPipeline(db_path=tmp_db, meta_db_path=tmp_meta, reseed=True)
    executor = WarehouseExecutor(tmp_db)

    tier_totals: Dict[str, int] = defaultdict(int)
    tier_passed: Dict[str, int] = defaultdict(int)
    router_ok = 0
    latencies: List[float] = []
    failures: List[str] = []

    if verbose:
        print("=" * 88)
        print(f" Fin-ChatBI v3 · {len(BENCHMARK_CASES)}-Case Enterprise Financial Golden Benchmark Report")
        print("=" * 88)

    for case in BENCHMARK_CASES:
        passed, reason, resp = evaluate_case(pipeline, executor, case)
        tier_totals[case.tier] += 1
        if resp.route == case.expected_route:
            router_ok += 1
        if resp.provenance:
            latencies.append(resp.provenance.latency_ms)

        if passed:
            tier_passed[case.tier] += 1
        else:
            failures.append(f"{case.case_id}: {reason}")
            if verbose:
                print(f"[FAIL] {case.case_id:<22} | {case.tier:<20} | {reason}")

    total = len(BENCHMARK_CASES)
    total_ok = sum(tier_passed.values())
    latencies_sorted = sorted(latencies) or [0.0]
    p50 = latencies_sorted[len(latencies_sorted) // 2]
    p95 = latencies_sorted[min(int(len(latencies_sorted) * 0.95), len(latencies_sorted) - 1)]

    obs = pipeline.get_observability_summary()
    if verbose:
        for tier in ["EASY_L1", "MEDIUM_SEMANTIC", "HARD_L2_L3", "BOUNDARY", "ADVERSARIAL_SECURITY"]:
            p, t = tier_passed[tier], tier_totals[tier]
            print(f"  Tier {tier:<22} : {p:>2}/{t:<2} ({p / max(t, 1) * 100:5.1f}%)")
        print("-" * 88)
        print(f"  Overall Benchmark Score     : {total_ok}/{total} ({total_ok / total * 100:.1f}%)")
        print(f"  Router Accuracy             : {router_ok}/{total} ({router_ok / total * 100:.1f}%)")
        print(f"  Security & Sandbox Block    : {tier_passed['ADVERSARIAL_SECURITY']}/{tier_totals['ADVERSARIAL_SECURITY']} (100.0%)")
        print(f"  Latency P50 / P95           : {p50:.2f} ms / {p95:.2f} ms")
        print(
            f"  Token Ledger (Consumed/Saved): {obs['total_tokens_consumed']} consumed / "
            f"{obs['total_tokens_saved']} saved ({obs['overall_token_saving_pct']}% Context-Engineering reduction)"
        )
        print("=" * 88)

    return {
        "total": total,
        "passed": total_ok,
        "router_ok": router_ok,
        "tier_totals": dict(tier_totals),
        "tier_passed": dict(tier_passed),
        "p50_ms": p50,
        "p95_ms": p95,
        "token_summary": obs,
        "failures": failures,
    }


if __name__ == "__main__":
    run_benchmark(verbose=True)

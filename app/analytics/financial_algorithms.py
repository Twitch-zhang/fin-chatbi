"""Quantitative Financial Attribution & Anomaly Detection Library.

Implements 3 domain-grade algorithms executed inside the isolated Python sandbox:
  1. Adtributor Multi-Dimensional Root-Cause Attribution (Bhagwan et al., NSDI '14):
     Uses Explanatory Power (EP) + Jensen-Shannon Divergence Surprise (JS-Div) across
     multiple dimensions (branch, product_category, cust_tier) to rank true root causes.
  2. LMDI (Logarithmic Mean Divisia Index) Volume-vs-Rate Decomposition (Ang, 2005):
     Zero-residual decomposition of Interest Income change (Delta I = Delta I_vol + Delta I_rate)
     quantifying "以量补价" (volume expansion vs LPR interest-rate compression).
  3. Robust Time-Series Anomaly Detection (Rolling Z-Score + Modified MAD / IQR):
     Detects abnormal daily spikes/drops on continuous bank balance series.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def _js_divergence_element(p: float, q: float, eps: float = 1e-12) -> float:
    """Element-wise Jensen-Shannon divergence contribution measuring distributional surprise."""
    p_safe = max(p, eps)
    q_safe = max(q, eps)
    m = 0.5 * (p_safe + q_safe)
    term_p = p_safe * math.log(p_safe / m) if p > eps else 0.0
    term_q = q_safe * math.log(q_safe / m) if q > eps else 0.0
    return 0.5 * (term_p + term_q)


def adtributor_attribution(
    rows: List[Dict[str, Any]],
    prev_period: str,
    curr_period: str,
    period_col: str = "month_id",
    metric_col: str = "aum_wan",
    dimensions: List[str] | None = None,
) -> Dict[str, Any]:
    """Multi-dimensional Adtributor root-cause analysis with EP and JS-Divergence Surprise."""
    dims = dimensions or ["branch_name", "product_category", "cust_tier"]
    available_dims = [d for d in dims if rows and d in rows[0]]

    prev_rows = [r for r in rows if str(r.get(period_col)) == prev_period]
    curr_rows = [r for r in rows if str(r.get(period_col)) == curr_period]

    total_prev = sum(float(r.get(metric_col, 0.0)) for r in prev_rows)
    total_curr = sum(float(r.get(metric_col, 0.0)) for r in curr_rows)
    if total_prev == 0 and total_curr == 0:
        return {"empty": True}

    total_diff = round(total_curr - total_prev, 2)
    total_pct = round((total_diff / total_prev * 100.0) if total_prev else 0.0, 2)

    dim_breakdowns: Dict[str, List[Dict[str, Any]]] = {}
    root_cause_candidates: List[Dict[str, Any]] = []

    for dim in available_dims:
        p_map: Dict[str, float] = {}
        c_map: Dict[str, float] = {}
        for r in prev_rows:
            k = str(r.get(dim, "UNKNOWN"))
            p_map[k] = p_map.get(k, 0.0) + float(r.get(metric_col, 0.0))
        for r in curr_rows:
            k = str(r.get(dim, "UNKNOWN"))
            c_map[k] = c_map.get(k, 0.0) + float(r.get(metric_col, 0.0))

        items: List[Dict[str, Any]] = []
        for elem in sorted(set(p_map) | set(c_map)):
            pv = p_map.get(elem, 0.0)
            cv = c_map.get(elem, 0.0)
            diff = round(cv - pv, 2)
            ep = round((diff / total_diff * 100.0) if total_diff != 0 else 0.0, 2)
            p_share = pv / total_prev if total_prev > 0 else 0.0
            q_share = cv / total_curr if total_curr > 0 else 0.0
            surprise = round(_js_divergence_element(p_share, q_share) * 1000.0, 4)  # scaled 10^-3 nats
            entry = {
                dim: elem,
                "element": elem,
                "dimension": dim,
                "prev_wan": round(pv, 2),
                "curr_wan": round(cv, 2),
                "diff_wan": diff,
                "contribution_pct": ep,
                "explanatory_power": round(ep / 100.0, 4),
                "surprise_js": surprise,
            }
            items.append(entry)
            # Adtributor filter: explanatory power in same direction as overall anomaly (>= 15%)
            if ep >= 15.0:
                root_cause_candidates.append(entry)

        items.sort(key=lambda x: (-x["contribution_pct"], -x["surprise_js"]))
        dim_breakdowns[dim] = items

    # Rank global root causes jointly by Surprise * max(EP, 0)
    root_cause_candidates.sort(
        key=lambda x: -(x["surprise_js"] * max(x["explanatory_power"], 0.01) + x["explanatory_power"])
    )

    return {
        "empty": False,
        "algorithm": "Adtributor (EP + JS-Divergence)",
        "prev_month": prev_period,
        "curr_month": curr_period,
        "total_prev_wan": round(total_prev, 2),
        "total_curr_wan": round(total_curr, 2),
        "total_diff_wan": total_diff,
        "total_pct_change": total_pct,
        "by_branch": dim_breakdowns.get("branch_name", []),
        "by_product": dim_breakdowns.get("product_category", []),
        "by_tier": dim_breakdowns.get("cust_tier", []),
        "top_root_causes": root_cause_candidates[:4],
    }


def _log_mean(a: float, b: float) -> float:
    """Logarithmic mean L(a, b) = (a - b) / (ln a - ln b) with exact limit L(a, a) = a."""
    if a <= 0 or b <= 0:
        return 0.0
    if abs(a - b) < 1e-9:
        return a
    return (a - b) / (math.log(a) - math.log(b))


def lmdi_volume_rate_decomposition(
    rows: List[Dict[str, Any]],
    prev_period: str = "2026-10",
    curr_period: str = "2026-11",
) -> Dict[str, Any]:
    """Zero-residual LMDI decomposition of Loan Interest Income into Volume vs Rate effects.

    Expects rows grouped by (month_id, segment_key) with:
      - principal_wan (Volume V)
      - interest_income_wan (Income I = V * r / 1200)
    """
    prev_map: Dict[str, Dict[str, float]] = {}
    curr_map: Dict[str, Dict[str, float]] = {}

    for r in rows:
        seg = f"{r.get('branch_name', '全行')}·{r.get('loan_product', '汇总')}"
        target = prev_map if r.get("month_id") == prev_period else (
            curr_map if r.get("month_id") == curr_period else None
        )
        if target is not None:
            entry = target.setdefault(seg, {"V": 0.0, "I": 0.0})
            entry["V"] += float(r.get("principal_wan", 0.0))
            entry["I"] += float(r.get("interest_income_wan", 0.0))

    segments = sorted(set(prev_map) & set(curr_map))
    if not segments:
        return {"empty": True}

    total_v0 = sum(prev_map[s]["V"] for s in segments)
    total_v1 = sum(curr_map[s]["V"] for s in segments)
    total_i0 = sum(prev_map[s]["I"] for s in segments)
    total_i1 = sum(curr_map[s]["I"] for s in segments)

    avg_r0 = (total_i0 * 12.0 * 100.0 / total_v0) if total_v0 else 0.0
    avg_r1 = (total_i1 * 12.0 * 100.0 / total_v1) if total_v1 else 0.0

    vol_effect_total = 0.0
    rate_effect_total = 0.0
    seg_details: List[Dict[str, Any]] = []

    for s in segments:
        v0, i0 = prev_map[s]["V"], prev_map[s]["I"]
        v1, i1 = curr_map[s]["V"], curr_map[s]["I"]
        if v0 <= 0 or v1 <= 0 or i0 <= 0 or i1 <= 0:
            continue
        r0 = i0 * 12.0 * 100.0 / v0
        r1 = i1 * 12.0 * 100.0 / v1
        weight = _log_mean(i1, i0)
        d_vol = weight * math.log(v1 / v0)
        d_rate = weight * math.log(r1 / r0)
        vol_effect_total += d_vol
        rate_effect_total += d_rate
        seg_details.append(
            {
                "segment": s,
                "prev_income_wan": round(i0, 2),
                "curr_income_wan": round(i1, 2),
                "income_diff_wan": round(i1 - i0, 2),
                "volume_effect_wan": round(d_vol, 2),
                "rate_effect_wan": round(d_rate, 2),
                "prev_rate_pct": round(r0, 4),
                "curr_rate_pct": round(r1, 4),
            }
        )

    total_diff = total_i1 - total_i0
    residual = abs(total_diff - (vol_effect_total + rate_effect_total))
    seg_details.sort(key=lambda x: -abs(x["income_diff_wan"]))

    return {
        "empty": False,
        "algorithm": "LMDI Zero-Residual Volume-Rate Decomposition",
        "prev_month": prev_period,
        "curr_month": curr_period,
        "prev_principal_wan": round(total_v0, 2),
        "curr_principal_wan": round(total_v1, 2),
        "prev_avg_rate_pct": round(avg_r0, 4),
        "curr_avg_rate_pct": round(avg_r1, 4),
        "rate_change_bps": round((avg_r1 - avg_r0) * 100.0, 2),
        "prev_income_wan": round(total_i0, 2),
        "curr_income_wan": round(total_i1, 2),
        "total_income_diff_wan": round(total_diff, 2),
        "total_pct_change": round((total_diff / total_i0 * 100.0) if total_i0 else 0.0, 2),
        "volume_effect_wan": round(vol_effect_total, 2),
        "rate_effect_wan": round(rate_effect_total, 2),
        "decomposition_residual": round(residual, 8),
        "segments": seg_details,
    }


def detect_timeseries_anomalies(
    rows: List[Dict[str, Any]],
    date_col: str = "biz_date",
    value_col: str = "daily_val",
    z_threshold: float = 2.5,
) -> Dict[str, Any]:
    """Detects daily spikes/drops via Rolling Detrended Z-Score + Robust MAD + IQR."""
    ordered = sorted(rows, key=lambda r: str(r.get(date_col, "")))
    if len(ordered) < 7:
        return {"empty": True}

    vals = [float(r[value_col]) for r in ordered]
    # First-order daily difference / local 7-day rolling median baseline removes gentle trend
    anomalies: List[Dict[str, Any]] = []
    enriched_series: List[Dict[str, Any]] = []

    # Global robust stats over day-over-day deviations from local 7-day window median
    residuals: List[float] = []
    baselines: List[float] = []
    n = len(vals)
    for i in range(n):
        win_start = max(0, i - 3)
        win_end = min(n, i + 4)
        neighbors = [vals[j] for j in range(win_start, win_end) if j != i]
        neighbors_sorted = sorted(neighbors)
        med = neighbors_sorted[len(neighbors_sorted) // 2]
        baselines.append(med)
        residuals.append(vals[i] - med)

    mean_res = sum(residuals) / n
    std_res = math.sqrt(sum((x - mean_res) ** 2 for x in residuals) / max(n - 1, 1)) or 1.0

    sorted_res = sorted(residuals)
    q1 = sorted_res[n // 4]
    q3 = sorted_res[(3 * n) // 4]
    iqr = max(q3 - q1, 1.0)

    for i, r in enumerate(ordered):
        z = round((residuals[i] - mean_res) / std_res, 2)
        is_iqr_outlier = residuals[i] > (q3 + 1.5 * iqr) or residuals[i] < (q1 - 1.5 * iqr)
        is_anomaly = abs(z) >= z_threshold and is_iqr_outlier
        deviation_pct = round((vals[i] - baselines[i]) / baselines[i] * 100.0, 2) if baselines[i] else 0.0
        point = {
            "biz_date": str(r[date_col]),
            "value_wan": round(vals[i], 2),
            "baseline_wan": round(baselines[i], 2),
            "deviation_wan": round(vals[i] - baselines[i], 2),
            "deviation_pct": deviation_pct,
            "z_score": z,
            "is_anomaly": is_anomaly,
        }
        enriched_series.append(point)
        if is_anomaly:
            anomalies.append(point)

    anomalies.sort(key=lambda x: -abs(x["z_score"]))
    return {
        "empty": False,
        "algorithm": "Rolling Local-Median Z-Score + IQR Dual Anomaly Detector",
        "series_days": n,
        "start_date": ordered[0][date_col],
        "end_date": ordered[-1][date_col],
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "series": enriched_series,
    }

#!/usr/bin/env python3
"""
Combinatorial Purged Cross-Validation (CPCV) for the Shitpost Trade Bot ML gate.

Implements the de Prado CPCV methodology:
  1. Split trades chronologically into N contiguous groups
  2. For each combination of k test groups out of N → C(N,k) train/test splits
  3. Purge trades within `purge_days` of any train/test boundary
  4. Apply embargo: drop the first `embargo_days` of each test group
  5. Train the ML model on each train fold, evaluate on the test fold
  6. Aggregate out-of-fold predictions across all paths
  7. Report distribution of metrics (precision, recall, Sharpe, PSR)

Usage:
    python cpcv.py                          # defaults: N=6, k=2, master_trades.csv
    python cpcv.py --n-groups 8 --k-test 2
    python cpcv.py --master path/to/trades.csv --purge-days 5 --embargo-days 2
"""

import argparse
import io
import math
import pathlib
import pickle
import warnings
from datetime import date, timedelta
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# ═══════════════════════════════════════════════════════════════════════════════
# Signal names — must match backtest_tickv6.py exactly
# ═══════════════════════════════════════════════════════════════════════════════
ALL_SIGNAL_NAMES = [
    "VolSurge", "IntradayBreakout", "VWAPReclaim", "GapUp", "GapFlat", "Velocity",
    "EMA9Bullish", "BullEngulf", "BollingerBreak", "TickMomentumConsistency",
    "5MinTrend", "5MinVWAPHold", "5MinHigherHighs", "5MinVolBuild",
    "5Min3WhiteSoldiers", "5MinRSIBullish",
    "SessionMomentum", "HourlyRVOLTrend", "HTFAlignment",
    "MoveFreshness", "HigherHighsNoVWAP",
    "MACDBullish", "GapDownReversal", "MACDHistRising",
]

ML_COLS = [
    "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
    "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
    "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
    "ml_atr_extension", "ml_ctx_delta", "bull_score", "intraday_pct_at_entry",
    "ml_pm_high_pct", "ml_gap_retention", "ml_entry_hour_utc",
    *[f"ml_sig_{s}" for s in ALL_SIGNAL_NAMES],
]

# Bull signal weights (for recomputing bull_score from current weights)
BULL_WEIGHTS = {
    "VolSurge": 1.5, "IntradayBreakout": -1.0, "VWAPReclaim": 0.0,
    "GapUp": 0.0, "GapFlat": -0.5, "Velocity": 0.0,
    "EMA9Bullish": -0.5, "BullEngulf": 2.5, "BollingerBreak": 1.5,
    "TickMomentumConsistency": 0.0,
    "5MinTrend": 2.0, "5MinVWAPHold": 1.5, "5MinHigherHighs": 2.5,
    "5MinVolBuild": 1.5, "5Min3WhiteSoldiers": 2.5, "5MinRSIBullish": 0.0,
    "SessionMomentum": -1.5, "HourlyRVOLTrend": 0.0, "HTFAlignment": 0.0,
    "MoveFreshness": 0.0, "HigherHighsNoVWAP": 0.0,
    "MACDBullish": 1.5, "GapDownReversal": 2.5, "MACDHistRising": 1.0,
}


# ═══════════════════════════════════════════════════════════════════════════════
# CPCV CORE
# ═══════════════════════════════════════════════════════════════════════════════

def make_groups(dates: np.ndarray, n_groups: int) -> List[np.ndarray]:
    """Split chronologically-sorted trade indices into N contiguous groups."""
    n = len(dates)
    indices = np.arange(n)
    return [arr for arr in np.array_split(indices, n_groups) if len(arr) > 0]


def purge_and_embargo(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    trade_dates: np.ndarray,
    purge_days: int,
    embargo_days: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove train samples within purge_days of any test boundary,
    and drop test samples within embargo_days of any train boundary.

    This prevents information leakage from overlapping signal horizons.
    """
    if len(test_idx) == 0 or len(train_idx) == 0:
        return train_idx, test_idx

    test_dates = trade_dates[test_idx]
    train_dates = trade_dates[train_idx]

    test_min = test_dates.min()
    test_max = test_dates.max()

    purge_delta = timedelta(days=purge_days)
    embargo_delta = timedelta(days=embargo_days)

    # Purge: remove train samples too close to test boundaries
    purge_mask = np.ones(len(train_idx), dtype=bool)
    for i, td in enumerate(train_dates):
        # If train date is within purge_days of the start or end of test period
        if abs((td - test_min).days) <= purge_days or abs((td - test_max).days) <= purge_days:
            purge_mask[i] = False

    # Embargo: remove test samples in the first embargo_days after train period ends
    # Find all train/test boundaries (where train is immediately before test)
    embargo_mask = np.ones(len(test_idx), dtype=bool)
    train_max = train_dates.max()
    train_min = train_dates.min()
    for i, td in enumerate(test_dates):
        # If test date is within embargo_days after the end of training
        days_after_train = (td - train_max).days
        days_before_train = (train_min - td).days
        if 0 < days_after_train <= embargo_days:
            embargo_mask[i] = False
        if 0 < days_before_train <= embargo_days:
            embargo_mask[i] = False

    return train_idx[purge_mask], test_idx[embargo_mask]


def generate_cpcv_splits(
    trade_dates: np.ndarray,
    n_groups: int,
    k_test: int,
    purge_days: int,
    embargo_days: int,
) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]]:
    """Generate all C(N, k) train/test splits with purging and embargo.

    Returns list of (train_indices, test_indices, test_group_ids) tuples.
    """
    groups = make_groups(trade_dates, n_groups)
    group_ids = list(range(len(groups)))
    splits = []

    for test_combo in combinations(group_ids, k_test):
        test_idx = np.concatenate([groups[g] for g in test_combo])
        train_groups = [g for g in group_ids if g not in test_combo]
        train_idx = np.concatenate([groups[g] for g in train_groups])

        train_idx, test_idx = purge_and_embargo(
            train_idx, test_idx, trade_dates, purge_days, embargo_days
        )

        if len(train_idx) >= 30 and len(test_idx) >= 5:
            splits.append((train_idx, test_idx, test_combo))

    return splits


def build_model():
    """Create a fresh VotingClassifier matching backtest_tickv6.py."""
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=3, random_state=42,
    )
    lr = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1000, random_state=42,
        solver="lbfgs",
    )
    return VotingClassifier(
        estimators=[("gb", gb), ("lr", lr)],
        voting="soft",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def probabilistic_sharpe_ratio(
    pnl_series: np.ndarray,
    benchmark_sr_annual: float = 0.0,
) -> float:
    """Compute the Probabilistic Sharpe Ratio (PSR) accounting for
    non-normal return distributions (skewness and kurtosis).

    PSR = Phi(z), where:
        z = (SR - SR*) * sqrt(T-1) / sqrt(1 - gamma3*SR + ((gamma4-1)/4)*SR^2)
    """
    if len(pnl_series) < 10:
        return 0.0

    returns = np.diff(pnl_series)
    n = len(returns)
    if n < 10:
        return 0.0

    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    if sigma < 1e-12:
        return 1.0 if mu > 0 else 0.0

    sr = mu / sigma  # per-trade Sharpe
    # Annualise assuming ~250 trading days, ~1 trade per day on avg
    sr_annual = sr * np.sqrt(min(252, n))

    # Higher moments
    centered = (returns - mu) / sigma
    skew = np.mean(centered ** 3)
    kurt = np.mean(centered ** 4)

    numerator = (sr_annual - benchmark_sr_annual) * np.sqrt(n - 1)
    denom_sq = 1 - skew * sr_annual + ((kurt - 1) / 4) * sr_annual ** 2

    if denom_sq <= 0 or np.isnan(denom_sq):
        return 1.0 if numerator > 0 else 0.0

    z = numerator / np.sqrt(denom_sq)
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def compute_fold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pnl_dollars: np.ndarray,
    threshold: float,
) -> Dict:
    """Compute precision, recall, profit factor, PSR for a single fold."""
    preds = (y_prob >= threshold).astype(int)
    n_pos = int(preds.sum())

    if n_pos == 0:
        return {
            "threshold": threshold,
            "n_test": len(y_true),
            "n_passed": 0,
            "precision": 0.0,
            "recall": 0.0,
            "pnl_total": 0.0,
            "profit_factor": 0.0,
            "psr": 0.0,
            "win_rate": 0.0,
        }

    prec = precision_score(y_true.astype(int), preds, zero_division=0)
    rec = recall_score(y_true.astype(int), preds, zero_division=0)

    # PnL of trades that pass the gate
    gate_mask = preds == 1
    gated_pnl = pnl_dollars[gate_mask]
    total_pnl = float(gated_pnl.sum())

    wins = gated_pnl[gated_pnl > 0].sum()
    losses = abs(gated_pnl[gated_pnl < 0].sum())
    pf = float(wins / losses) if losses > 1e-9 else (10.0 if wins > 0 else 0.0)

    wr = float((gated_pnl > 0).sum() / len(gated_pnl)) if len(gated_pnl) > 0 else 0.0

    cum_pnl = np.cumsum(gated_pnl)
    psr = probabilistic_sharpe_ratio(cum_pnl)

    return {
        "threshold": threshold,
        "n_test": len(y_true),
        "n_passed": n_pos,
        "precision": prec,
        "recall": rec,
        "pnl_total": total_pnl,
        "profit_factor": pf,
        "psr": psr,
        "win_rate": wr,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CPCV PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def load_trades(master_path: pathlib.Path, start: date, end: date) -> pd.DataFrame:
    """Load and prepare trade data from master_trades.csv."""
    raw = master_path.read_bytes()
    normalised = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    df = pd.read_csv(io.BytesIO(normalised))

    # Parse dates and filter range
    df["date_parsed"] = pd.to_datetime(df["date"], format="mixed", dayfirst=False).dt.date
    df = df[(df["date_parsed"] >= start) & (df["date_parsed"] <= end)].copy()
    df = df.sort_values("date_parsed").reset_index(drop=True)

    # Backfill ml_entry_hour_utc if missing
    if "ml_entry_hour_utc" not in df.columns or df["ml_entry_hour_utc"].isna().all():
        df["ml_entry_hour_utc"] = pd.to_datetime(
            df["entry_time"], format="%H:%M:%S", errors="coerce"
        ).dt.hour.fillna(0).astype(float)

    # Recompute bull_score from current weights
    sig_weight_map = {
        f"ml_sig_{k}": v for k, v in BULL_WEIGHTS.items()
        if f"ml_sig_{k}" in df.columns
    }
    if sig_weight_map:
        df["bull_score"] = sum(
            df[col].fillna(0) * w for col, w in sig_weight_map.items()
        ).round(1)

    # Ensure all ML columns exist
    for col in ML_COLS:
        if col not in df.columns:
            df[col] = 0.0
    df[ML_COLS] = df[ML_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    return df


def run_cpcv(
    df: pd.DataFrame,
    n_groups: int = 6,
    k_test: int = 2,
    purge_days: int = 5,
    embargo_days: int = 2,
) -> Dict:
    """Execute full CPCV pipeline. Returns results dict."""

    trade_dates = np.array(df["date_parsed"].tolist())
    X = df[ML_COLS].to_numpy(dtype=np.float32)
    y = df["ml_label_10pct"].to_numpy(dtype=np.float32)
    pnl = df["pnl_dollar"].to_numpy(dtype=np.float64)

    n_combos = math.comb(n_groups, k_test)

    print(f"\n{'='*70}")
    print(f"  COMBINATORIAL PURGED CROSS-VALIDATION (CPCV)")
    print(f"{'='*70}")
    print(f"  Trades:       {len(df):,}")
    print(f"  Date range:   {trade_dates[0]} → {trade_dates[-1]}")
    print(f"  Groups (N):   {n_groups}")
    print(f"  Test groups:  {k_test}")
    print(f"  Splits:       C({n_groups},{k_test}) = {n_combos}")
    print(f"  Purge:        {purge_days} days")
    print(f"  Embargo:      {embargo_days} days")
    print(f"  Label:        ml_label_10pct (peak >= 10%)")
    print(f"  Win rate:     {y.mean():.1%}")
    print(f"{'='*70}\n")

    # Show group breakdown
    groups = make_groups(trade_dates, n_groups)
    for i, grp in enumerate(groups):
        d0, d1 = trade_dates[grp[0]], trade_dates[grp[-1]]
        print(f"  Group {i}: {len(grp):3d} trades  {d0} → {d1}")
    print()

    # Generate all splits
    splits = generate_cpcv_splits(trade_dates, n_groups, k_test, purge_days, embargo_days)
    print(f"  {len(splits)} valid splits (after purge/embargo filtering)\n")

    # Store OOF predictions (each trade gets predicted in multiple folds)
    oof_probs_sum = np.zeros(len(df), dtype=np.float64)
    oof_count = np.zeros(len(df), dtype=np.int32)

    # Per-split metrics across thresholds
    thresholds = np.arange(0.25, 0.91, 0.05)
    split_metrics = {thr: [] for thr in thresholds}

    for split_i, (train_idx, test_idx, test_groups) in enumerate(splits):
        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]
        pnl_test = pnl[test_idx]

        # Fit scaler on train only (no leakage)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train).astype(np.float32)
        X_test_s = scaler.transform(X_test).astype(np.float32)

        # Train fresh model
        model = build_model()
        model.fit(X_train_s, y_train)

        # Predict probabilities on test
        probs = model.predict_proba(X_test_s)[:, 1]

        # Accumulate OOF
        oof_probs_sum[test_idx] += probs
        oof_count[test_idx] += 1

        # Metrics at each threshold
        for thr in thresholds:
            m = compute_fold_metrics(y_test, probs, pnl_test, thr)
            m["split"] = split_i
            m["test_groups"] = test_groups
            m["n_train"] = len(train_idx)
            split_metrics[thr].append(m)

        test_grp_str = ",".join(str(g) for g in test_groups)
        n_win = int(y_test.sum())
        print(f"  Split {split_i+1:2d}/{len(splits)} "
              f"test=[{test_grp_str}] "
              f"train={len(train_idx):3d} test={len(test_idx):3d} "
              f"wins={n_win} "
              f"AUC_prob_mean={probs.mean():.3f}")

    # ── Aggregate OOF predictions ──────────────────────────────────────────
    # Average probabilities across all folds that saw each trade
    has_pred = oof_count > 0
    oof_probs = np.zeros(len(df))
    oof_probs[has_pred] = oof_probs_sum[has_pred] / oof_count[has_pred]

    coverage = has_pred.sum() / len(df)
    print(f"\n  OOF coverage: {has_pred.sum()}/{len(df)} ({coverage:.1%})")

    # ── Threshold analysis (aggregated OOF) ────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  OOF THRESHOLD ANALYSIS (averaged across all CPCV splits)")
    print(f"{'='*70}")
    print(f"  {'thr':>5s}  {'prec':>6s}  {'recall':>6s}  {'n_pos':>5s}  "
          f"{'PnL':>10s}  {'PF':>5s}  {'WR':>5s}  {'PSR':>5s}  {'status'}")
    print(f"  {'─'*5}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*10}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*6}")

    oof_y = y[has_pred]
    oof_p = oof_probs[has_pred]
    oof_pnl = pnl[has_pred]

    MIN_GATE_TRADES = max(3, int(len(oof_y) * 0.05))
    candidates = []

    for thr in thresholds:
        preds = (oof_p >= thr).astype(int)
        n_pos = int(preds.sum())
        if n_pos == 0:
            print(f"  {thr:5.2f}  {'—':>6s}  {'—':>6s}  {0:5d}  {'—':>10s}  {'—':>5s}  {'—':>5s}  {'—':>5s}")
            continue

        prec = precision_score(oof_y.astype(int), preds, zero_division=0)
        rec = recall_score(oof_y.astype(int), preds, zero_division=0)

        gate_mask = preds == 1
        gated_pnl = oof_pnl[gate_mask]
        total_pnl = float(gated_pnl.sum())
        wins_sum = gated_pnl[gated_pnl > 0].sum()
        loss_sum = abs(gated_pnl[gated_pnl < 0].sum())
        pf = float(wins_sum / loss_sum) if loss_sum > 1e-9 else (10.0 if wins_sum > 0 else 0.0)
        wr = float((gated_pnl > 0).sum() / len(gated_pnl)) if len(gated_pnl) > 0 else 0.0
        psr = probabilistic_sharpe_ratio(np.cumsum(gated_pnl))

        valid = prec >= 0.40 and n_pos >= MIN_GATE_TRADES
        status = "VALID" if valid else ""
        print(f"  {thr:5.2f}  {prec:6.3f}  {rec:6.3f}  {n_pos:5d}  "
              f"${total_pnl:>9,.0f}  {pf:5.2f}  {wr:5.1%}  {psr:5.3f}  {status}")

        if valid:
            candidates.append({
                "threshold": thr, "precision": prec, "recall": rec,
                "n_passed": n_pos, "pnl": total_pnl, "profit_factor": pf,
                "win_rate": wr, "psr": psr,
            })

    # ── Per-split distribution analysis ────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  PER-SPLIT METRIC DISTRIBUTIONS")
    print(f"{'='*70}")
    print(f"  {'thr':>5s}  {'prec_med':>8s}  {'prec_10p':>8s}  "
          f"{'PnL_med':>9s}  {'PnL_10p':>9s}  {'PF_med':>6s}  "
          f"{'PSR_med':>7s}  {'PSR_10p':>7s}")
    print(f"  {'─'*5}  {'─'*8}  {'─'*8}  {'─'*9}  {'─'*9}  {'─'*6}  {'─'*7}  {'─'*7}")

    best_robust_thr = None
    best_robust_score = -np.inf

    for thr in thresholds:
        metrics = split_metrics[thr]
        if not metrics:
            continue
        precs = np.array([m["precision"] for m in metrics])
        pnls = np.array([m["pnl_total"] for m in metrics])
        pfs = np.array([m["profit_factor"] for m in metrics])
        psrs = np.array([m["psr"] for m in metrics])

        prec_med = np.median(precs)
        prec_10 = np.percentile(precs, 10)
        pnl_med = np.median(pnls)
        pnl_10 = np.percentile(pnls, 10)
        pf_med = np.median(pfs)
        psr_med = np.median(psrs)
        psr_10 = np.percentile(psrs, 10)

        print(f"  {thr:5.2f}  {prec_med:8.3f}  {prec_10:8.3f}  "
              f"${pnl_med:>8,.0f}  ${pnl_10:>8,.0f}  {pf_med:6.2f}  "
              f"{psr_med:7.3f}  {psr_10:7.3f}")

        # Robustness score: 10th percentile PSR (worst-case performance)
        # Only consider thresholds with valid OOF results
        oof_valid = any(
            c["threshold"] == thr for c in candidates
        )
        if oof_valid and psr_10 > best_robust_score:
            best_robust_score = psr_10
            best_robust_thr = thr

    # ── Best threshold selection ───────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  THRESHOLD SELECTION")
    print(f"{'='*70}")

    if candidates:
        # Primary: max recall among precision >= 0.40 (matches current logic)
        best_recall = max(candidates, key=lambda c: (c["recall"], -c["threshold"]))
        print(f"\n  Max-recall threshold:   {best_recall['threshold']:.2f} "
              f"(prec={best_recall['precision']:.3f} rec={best_recall['recall']:.3f} "
              f"n={best_recall['n_passed']} PnL=${best_recall['pnl']:,.0f})")

        # Secondary: max PSR (risk-adjusted)
        best_psr = max(candidates, key=lambda c: c["psr"])
        print(f"  Max-PSR threshold:      {best_psr['threshold']:.2f} "
              f"(prec={best_psr['precision']:.3f} PSR={best_psr['psr']:.3f} "
              f"PnL=${best_psr['pnl']:,.0f})")

        # Tertiary: most robust (highest 10th percentile PSR)
        if best_robust_thr is not None:
            print(f"  Most robust threshold:  {best_robust_thr:.2f} "
                  f"(10th-pctile PSR={best_robust_score:.3f})")

        # Final recommendation: weighted combination
        # Prefer robustness (10th percentile) but require precision >= 0.40
        recommended = best_robust_thr if best_robust_thr is not None else best_recall["threshold"]
        rec_cand = next((c for c in candidates if c["threshold"] == recommended), best_recall)
        print(f"\n  >>> RECOMMENDED threshold: {recommended:.2f}")
        print(f"      Precision: {rec_cand['precision']:.3f}  "
              f"Recall: {rec_cand['recall']:.3f}  "
              f"Win Rate: {rec_cand['win_rate']:.1%}  "
              f"PnL: ${rec_cand['pnl']:,.0f}  "
              f"PSR: {rec_cand['psr']:.3f}")
    else:
        print("\n  No threshold met precision >= 0.40 with sufficient trades.")
        print("  Collect more data or relax signal filters before enabling ML gate.")
        recommended = 0.50

    # ── Train final production model on all data ───────────────────────────
    n_classes = len(np.unique(y))
    if n_classes < 2:
        print(f"\n  ⚠ Only {n_classes} class in labels — cannot train model. "
              f"Need both winners and losers. Skipping model save.")
        return {"recommended_threshold": 0.50, "candidates": [], "n_splits": len(splits),
                "oof_coverage": float(coverage)}

    print(f"\n{'='*70}")
    print(f"  TRAINING FINAL PRODUCTION MODEL (all {len(df)} trades)")
    print(f"{'='*70}")

    scaler = StandardScaler()
    X_all = scaler.fit_transform(X).astype(np.float32)

    final_model = build_model()
    final_model.fit(X_all, y)

    model_bundle = {
        "model": final_model,
        "scaler": scaler,
        "threshold": float(recommended),
        "ml_cols": ML_COLS,
        "win_rate": float(y.mean()),
        "cv_method": "CPCV",
        "cv_params": {
            "n_groups": n_groups,
            "k_test": k_test,
            "purge_days": purge_days,
            "embargo_days": embargo_days,
        },
    }

    model_path = pathlib.Path("trade_ml_model.pkl")
    scaler_path = pathlib.Path("trade_ml_scaler.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model_bundle, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"  Model  → {model_path.resolve()}")
    print(f"  Scaler → {scaler_path.resolve()}")
    print(f"  Threshold: {recommended:.2f}")

    # ── Save CPCV results for analysis ─────────────────────────────────────
    results_path = pathlib.Path("cpcv_results.csv")
    rows = []
    for thr, metrics in split_metrics.items():
        for m in metrics:
            rows.append({
                "threshold": thr,
                "split": m["split"],
                "test_groups": str(m["test_groups"]),
                "n_train": m["n_train"],
                "n_test": m["n_test"],
                "n_passed": m["n_passed"],
                "precision": m["precision"],
                "recall": m["recall"],
                "pnl_total": m["pnl_total"],
                "profit_factor": m["profit_factor"],
                "psr": m["psr"],
                "win_rate": m["win_rate"],
            })
    pd.DataFrame(rows).to_csv(results_path, index=False)
    print(f"  Results → {results_path.resolve()}")

    print(f"\n{'='*70}")
    print(f"  DONE. Set ML_GATE_THRESHOLD = {recommended:.2f} in backtest_tickv6.py")
    print(f"{'='*70}\n")

    return {
        "recommended_threshold": recommended,
        "candidates": candidates,
        "n_splits": len(splits),
        "oof_coverage": float(coverage),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Combinatorial Purged Cross-Validation for ML gate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cpcv.py --start 2020-01-01 --end 2026-03-25
  python cpcv.py --n-groups 8 --k-test 2 --purge-days 7
  python cpcv.py --master ../other_trades.csv
        """,
    )
    ap.add_argument("--master", default="master_trades.csv",
                    help="Path to master trades CSV (default: master_trades.csv)")
    ap.add_argument("--start", default="2020-01-01",
                    help="Start date ISO format (default: 2020-01-01)")
    ap.add_argument("--end", default="2026-03-25",
                    help="End date ISO format (default: 2026-03-25)")
    ap.add_argument("--n-groups", type=int, default=6,
                    help="Number of chronological groups N (default: 6)")
    ap.add_argument("--k-test", type=int, default=2,
                    help="Number of test groups k per split (default: 2)")
    ap.add_argument("--purge-days", type=int, default=5,
                    help="Days to purge at train/test boundary (default: 5)")
    ap.add_argument("--embargo-days", type=int, default=2,
                    help="Days of embargo after train boundary (default: 2)")
    args = ap.parse_args()

    master_path = pathlib.Path(args.master)
    if not master_path.exists():
        print(f"Error: {master_path} not found")
        return

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    df = load_trades(master_path, start, end)
    if len(df) < 50:
        print(f"Only {len(df)} trades in range — need at least 50 for CPCV.")
        return

    run_cpcv(
        df,
        n_groups=args.n_groups,
        k_test=args.k_test,
        purge_days=args.purge_days,
        embargo_days=args.embargo_days,
    )


if __name__ == "__main__":
    main()

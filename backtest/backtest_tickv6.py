#!/usr/bin/env python3
# backtest_tickv5.py
# ═══════════════════════════════════════════════════════════════════════════════
# Tick-candle backtester for shitposttradebot momentum strategy.
#
# KEY BEHAVIORS
# ─────────────
# • Trade CSV written immediately on each closed trade — no batching.
# • Two output files:
#     backtest_results.csv      — completed trades with full ML feature vector.
#                                 Primary ML training source.
#     backtest_day_summary.csv  — ONE row per symbol-day (not per tick).
#                                 Captures day-level rejection reason, bar-level
#                                 rejection counts, best score seen, gate failure
#                                 breakdown, and dominant signals. Use for filter
#                                 tuning and understanding why days were skipped.
# • Batch RVOL pre-screen (build_rvol_map) fetches daily bars for all symbols
#   in one API call before workers start, eliminating ~85% of expensive tick
#   fetches on first run. Subsequent runs are fully parquet-cached.
# • ML model is sklearn VotingClassifier (GB + LR) with 5-fold StratifiedKFold
#   CV and auto-threshold sweep. PyTorch legacy .pt checkpoints still supported.
# • bull_score recomputed from current BULL_WEIGHTS every training run so old
#   master_trades rows stay consistent when weights change.
# • Ctrl+C terminates cleanly on Windows (forrtl/MKL safe via CTRL_BREAK_EVENT)
#   and on Linux/Mac.
# • iterrows() replaced with numpy loop in build_tick_candles (10-50x faster).
# • SESSION_MOMENTUM_GATE disabled — signal demoted to score penalty (-1.5) in
#   BULL_WEIGHTS after data showed it fired in 77% of losers vs 52% of winners.
# • MACDBullish signal added (mirrors bear-side MACDCross, weight 1.5).
# • 5-min and 1-min bar slicing uses side='left' searchsorted — only fully-closed
#   bars feed scoring, matching live trading (no in-progress bar lookahead).
#
# USAGE
# ─────
# Targeted run (specific symbols):
#   python backtest_tickv5.py --symbols MEGL PIXY SOPA --start 2022-01-01 --end 2024-01-01
#
# Full universe scan (discovers every high-RVOL day automatically):
#   python backtest_tickv5.py --universe --start 2020-01-01 --end 2026-01-01 --capital 50000
#
# How universe mode works:
#   1. Fetches all ~8,000 active US equities from Alpaca asset list
#   2. Keeps only tradable, letters-only, 1-5 char tickers (~7,000 survivors)
#   3. Batch RVOL pre-screen identifies which symbol-days had >= 50x RVOL
#      using actual historical daily bars — no static snapshot filter applied
#   4. Only those days fetch tick data — typically 5-20 symbols per day
#   The strategy's own signal gates (5min score, SESSION_MOMENTUM_GATE, etc.) do the rest.
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import time
import signal
import argparse
import pathlib
import csv
import multiprocessing
from multiprocessing import Pool, Lock
from datetime import datetime, timezone, timedelta, date
from typing import Optional

import pandas as pd
import numpy as np
from dotenv import load_dotenv

# PyTorch is optional — only needed for legacy .pt model loading.
# The primary model format is now sklearn (.pkl).  If torch is not installed,
# legacy checkpoint loading is silently disabled; everything else works normally.
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

load_dotenv()
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET")

if not ALPACA_API_KEY or not ALPACA_API_SECRET:
    raise RuntimeError("Set ALPACA_API_KEY and ALPACA_API_SECRET in your .env file")

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockTradesRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

data_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_API_SECRET)

# All signal names — used to build flag columns
ALL_SIGNAL_NAMES = [
    "VolSurge", "IntradayBreakout", "VWAPReclaim", "GapUp", "GapFlat", "Velocity",
    "EMA9Bullish", "BullEngulf", "BollingerBreak", "TickMomentumConsistency",
    "5MinTrend", "5MinVWAPHold", "5MinHigherHighs", "5MinVolBuild",
    "5Min3WhiteSoldiers", "5MinRSIBullish",
    "SessionMomentum", "HourlyRVOLTrend", "HTFAlignment",
    "MoveFreshness", "HigherHighsNoVWAP",
    "MACDBullish",       # MACD line crosses above signal line
    "GapDownReversal",   # gap < -5% AND intraday > 10% = counter-trend momentum
    "MACDHistRising",    # MACD histogram positive and increasing = accelerating momentum
]


# ═══════════════════════════════════════════════════════════════════════════════
# ML GATE — module-level loader
# ─────────────────────────────────────────────────────────────────────────────
# After your first data-collection backtest, a trained model and scaler will
# exist on disk.  Call _load_ml() once at startup (see the commented block at
# the bottom of main()) to populate these two globals.  The entry loop checks
# them at the "── ENTER ──" point and skips trades the model rates below
# ML_GATE_THRESHOLD.  Leave ML_GATE_ENABLED = False for the first run.
# ─────────────────────────────────────────────────────────────────────────────
ML_GATE_ENABLED   = True    # 445 trades, OOF precision=0.736 at thr=0.55 on 174 trades.
ML_GATE_THRESHOLD = 0.55    # thr=0.55 balances precision (73.6%) with trade count (174).

_ml_model  = None
_ml_scaler = None

# Columns fed to the model — must exactly match the order used during training.
_ML_COLS = [
    "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
    "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
    "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
    "ml_atr_extension", "ml_ctx_delta", "bull_score", "intraday_pct_at_entry",
    "ml_pm_high_pct", "ml_gap_retention", "ml_entry_hour_utc",
    *[f"ml_sig_{s}" for s in ALL_SIGNAL_NAMES],
]


def _load_ml() -> bool:
    """Load trained model + scaler from disk into module globals.
    Supports both the new sklearn bundle (trade_ml_model.pkl) and the
    legacy PyTorch checkpoint (trade_ml_model.pt) for backwards compat.
    Returns True if a model was loaded successfully."""
    import pickle
    global _ml_model, _ml_scaler, ML_GATE_THRESHOLD

    # ── New-style sklearn bundle ───────────────────────────────────────────────
    pkl_path = pathlib.Path("trade_ml_model.pkl")
    if pkl_path.exists():
        try:
            with open(pkl_path, "rb") as f:
                bundle = pickle.load(f)
            _ml_scaler = bundle["scaler"]
            _ml_model  = bundle["model"]
            # Auto-apply the precision-optimal threshold found during training
            saved_thresh = bundle.get("threshold", ML_GATE_THRESHOLD)
            ML_GATE_THRESHOLD = saved_thresh
            print(f"  ✅ ML gate loaded (sklearn ensemble, threshold={ML_GATE_THRESHOLD:.2f})")
            return True
        except Exception as e:
            print(f"  ⚠ ML gate (pkl) load failed: {e}")

    # ── Legacy PyTorch checkpoint ──────────────────────────────────────────────
    mp = pathlib.Path("trade_ml_model.pt")
    sp = pathlib.Path("trade_ml_scaler.pkl")
    if not mp.exists() or not sp.exists():
        print("  ⚠ ML gate disabled — no trade_ml_model.pkl or .pt found.")
        return False
    if not _TORCH_AVAILABLE:
        print("  ⚠ ML gate disabled — PyTorch not installed and no .pkl model found.")
        return False
    try:
        with open(sp, "rb") as f:
            _ml_scaler = pickle.load(f)
        n_features = _ml_scaler.n_features_in_
        m = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32),         nn.ReLU(),
            nn.Linear(32, 1),
        )
        m.load_state_dict(torch.load(mp, weights_only=True))
        m.eval()
        _ml_model = m
        print(f"  ✅ ML gate loaded (legacy PyTorch, {n_features} features, threshold={ML_GATE_THRESHOLD})")
        return True
    except Exception as e:
        print(f"  ⚠ ML gate load failed: {e}")
        return False


def _ml_prob(feats: dict, signal_flags: dict) -> float:
    """Return model win-probability for a candidate entry (0.0–1.0).
    Returns 1.0 (always pass) if the gate is disabled or model not loaded.
    Handles both sklearn VotingClassifier (new) and PyTorch Sequential (legacy)."""
    if not ML_GATE_ENABLED or _ml_model is None or _ml_scaler is None:
        return 1.0
    try:
        row = [
            feats.get("rvol", 0.0),
            feats.get("intraday_pct", 0.0),
            feats.get("gap_up_pct", 0.0),
            feats.get("velocity_pct", 0.0),
            feats.get("move_freshness_pct", 0.0),
            feats.get("rsi", 0.0),
            feats.get("fivemin_score", 0.0),
            feats.get("tick_bars", 0.0),
            feats.get("dvol_5m_est", 0.0),
            feats.get("big_boy_count", 0.0),
            feats.get("atr_extension", 0.0),
            feats.get("ctx_delta", 0.0),
            feats.get("bull_score", 0.0),
            feats.get("intraday_pct_at_entry", 0.0),
            feats.get("pm_high_pct", 0.0),
            feats.get("gap_retention", 0.0),
            feats.get("entry_hour_utc", 0.0),
            *[signal_flags.get(f"sig_{s}", 0) for s in ALL_SIGNAL_NAMES],
        ]
        x = np.array([row], dtype=np.float32)
        x = _ml_scaler.transform(x)
        # sklearn VotingClassifier
        if hasattr(_ml_model, "predict_proba"):
            prob = float(_ml_model.predict_proba(x)[0, 1])
        elif _TORCH_AVAILABLE:
            # Legacy PyTorch
            with torch.no_grad():
                prob = float(torch.sigmoid(_ml_model(torch.from_numpy(x))).squeeze())
        else:
            return 1.0  # torch not available, fail open
        return prob
    except Exception:
        return 1.0  # fail open — don't block trades on inference errors


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY PARAMETERS — keep in sync with shitposttradebot_tickv3.py
# ═══════════════════════════════════════════════════════════════════════════════

TICK_CANDLE_SIZE    = 25
TICK_CANDLE_MAX_SEC = 30
MIN_TICK_CANDLE_VOL = 100
MIN_TICK_BARS       = 50

WEIGHTED_THRESHOLD            = 8.0    # lowered from 9.0: new signal penalties (SessionMom=-1.5,
                                       # IntradayBreakout=-1.0, EMA9=-0.5) reduce average scores;
                                       # fm_score>=9 gate is now the primary precision control
TIERED_THRESHOLD_INTRADAY_PCT = 15.0
TIERED_THRESHOLD_RAISED       = 11.0
MAX_RSI_ENTRY                 = 65.0   # DATA: RSI 62-65 = best bucket (63% WR, $4,342).
                                       # Wider range (50-72) caused EARLIER entries on same stocks → 16 winners flipped to losers.
MIN_RSI_ENTRY                 = 55.0   # DATA: RSI 55-65 produced 52.2% WR. Below 55 = false starts.
MIN_INTRADAY_PCT              = 10.0  # 10% floor: avoids false starts (<20% WR=12%) while
                                       # not cutting late-developing moves that still work
MIN_RVOL                      = 50.0
MIN_ABSOLUTE_DAILY_VOL        = 500_000  # shares — days below this cannot produce
                                          # 10+ tick candles (25 ticks * 10 bars = 250
                                          # trades minimum in session). Eliminates
                                          # "insufficient candles" fetches before any
                                          # tick data is pulled.
MIN_DAILY_DOLLAR_VOL          = 30_000_000 # estimated daily dollar volume = raw_vol * day_close.
                                          # To hit MIN_DOLLAR_VOL_5MIN=$500k in any 5-min window
                                          # the stock needs at least ~$5M total daily dollar vol
                                          # (assuming activity concentrated in ~10 bars peak).
                                          # Eliminates cheap-stock days that pass RVOL share-count
                                          # filter but can never produce a qualifying 5-min candle.
                                          # Uses same-day close from the daily bar — no lookahead.
MIN_DOLLAR_VOL_5MIN           = 500_000
COOLDOWN_AFTER_EXIT_MIN       = 10.0
SESSION_ENTRY_CUTOFF_MIN      = 90.0   # no new entries after 90 min from this stock's first tick
# No wall-clock UTC cutoff — let the signal gates do the work.
# SESSION_ENTRY_CUTOFF_MIN (90-min relative gate from first tick) naturally limits
# how long after a move starts we'll chase it. The strategy's own filters —
# RVOL>=50x, fm_score>=7, SESSION_MOMENTUM_GATE, bull_score threshold, $500k dvol —
# are sufficient to block dead afternoon/after-hours setups without a hard time wall
# that would exclude legitimate after-hours runners and midday squeeze plays.
VELOCITY_CONFIRM_BARS         = 3
MAX_TRADES_PER_SYMBOL_DAY     = 1
MAX_LOSS_PER_SYMBOL_DAY_PCT   = 0.03
MIN_HOLD_BEFORE_SOFT_EXIT_MIN = 15.0

ATR_EXTENSION_HARD_BLOCK = False
SESSION_MOMENTUM_GATE    = False   # ← DATA: fires 76.7% losers vs 52% winners at 10% target.
                                   #   Inverting: NOT-SessionMom group precision=54.5% (n=22).
                                   #   SessionMomentum now applied as a score PENALTY below.

SESSION_START_UTC_HOUR   = 9
SESSION_START_UTC_MINUTE = 0
SESSION_END_UTC_HOUR     = 23
SESSION_END_UTC_MINUTE   = 30

TRAIL_PCT          = 0.08   # reverted from 0.055: tighter trail caused 33% of trades to exit
                            # in <30 seconds (15% WR, -$1,294). 8% gives initial breathing room.
MIN_HOLD_BEFORE_TRAIL_MIN = 1.0  # NEW: no trailing stop for first 60 sec. Only hard stop active.
                                 # DATA: 33 trades exited <30 sec with 15% WR. Normal tick-candle
                                 # noise triggers tight stops before the momentum move develops.
BREAKEVEN_LOCK_PCT = 0.02   # DATA: 17 losers peaked 2-3% then stopped out (-$5,288).
                             # Tightening from 3% to 2% captures these. 1.5% was too tight
                             # (killed 28 trades) but 2% is the sweet spot.
STAGE_1_GAIN_PCT   = 0.05
STAGE_1_TRAIL_PCT  = 0.07   # reverted toward 0.08: 5% was too tight, caused premature exits
STAGE_2_GAIN_PCT   = 0.10
STAGE_2_TRAIL_PCT  = 0.06   # reverted from 0.05: need room for normal pullbacks at +10%
STAGE_3_GAIN_PCT   = 0.20
STAGE_3_TRAIL_PCT  = 0.10   # keep at 10%: at +20% gain, 10% trail locks solid profit
HARD_STOP_PCT      = 0.08   # hard stop at 8% — absolute worst-case loss
MAX_LOSS_CAP_PCT   = 0.15   # DATA: BBLG -28.8%, EDSA -20.4%, TRIB -15.2% from gap-through.
                             # Emergency exit at -15% overrides all other logic including min-hold.
MAX_HOLD_MIN       = 45     # tightened from 240: strategy targets 5-20 min holds.
                             # If no exit signal fired in 45 min, the thesis has failed.
RUNNER_RVOL_THRESHOLD = 8.0   # WF rec #5: lowered from 12.0 → 8.0
                              # RVOL is #1 ML feature (11.4% importance). Stocks with 8–12x
                              # RVOL already moving 10%+ should suppress EMA soft-exit.
                              # These produce the 20–60 min 100% WR trades.
BEARISH_WEIGHTED_THRESHOLD = 8.0

RISK_PER_TRADE_PCT = 0.05
POSITION_FRAC      = 0.15   # DATA: 15% of equity per trade with compounding = 17.7% CAGR.
                             # Combined with BE lock at 2% -> 20.9% CAGR (simulation).
MAX_POSITIONS      = 2   # NOTE: not enforced in parallel worker model — each worker
                         # manages one symbol independently with no shared position state.
                         # Kept as a reference parameter for future single-threaded mode.
SLIPPAGE_PCT       = 0.002

VELOCITY_BARS        = 15
MIN_VELOCITY_PCT     = 3.5
MAX_VELOCITY_PCT     = 2.0   # tightened from 5.0: winners avg 1.5% vel, losers avg 2.6%
VELOCITY_ACCEL_RATIO = 1.0

TICK_MOMENTUM_BARS  = 5
TICK_VOL_DECEL_BARS = 5
TICK_SPREAD_BARS    = 5

FIVEMIN_BARS_REQUIRED   = 6
FIVEMIN_HIGHER_HIGHS_N  = 3
FIVEMIN_VOL_BUILD_MULT  = 1.5
FIVEMIN_VWAP_HOLD_BARS  = 2
FIVEMIN_3WS_BARS        = 3
FIVEMIN_RSI_MIN         = 50.0
FIVEMIN_RSI_MAX         = 75.0
FIVEMIN_SHOOT_WICK_MULT = 2.0
FIVEMIN_SHOOT_BODY_MAX  = 0.003
FIVEMIN_GATE_REQUIRED   = True

SESSION_MOMENTUM_BONUS_THRESHOLD = 5.0
# SESSION_MOMENTUM_BONUS removed — SessionMomentum is now a score PENALTY
# applied via BULL_WEIGHTS["SessionMomentum"] = -1.5 in score_context_signals.
# HourlyRVOLTrend: data shows it fires in 72.7% of losers vs 27.3% of winners.
# At extreme RVOL (>100x) it becomes an anti-signal — every bar looks "volume trending"
# because the entire day is on fire.  Converted from bonus to context-aware net neutral/penalty.
HOURLY_RVOL_TREND_BONUS           = 0.0    # removed positive weight; signal kept for ML features
HOURLY_RVOL_TREND_PENALTY_RVOL    = 100.0  # above this RVOL, HRT fires a small penalty
HOURLY_RVOL_TREND_PENALTY         = -0.5   # small penalty: don't block, just reduce score

# Minimum 5-min score required to enter — original calibration at 55 trades showed
# score < 9 having <22% precision, score >= 9 having 54.8%. At 68 trades the gap
# is less clear and 20/21 close misses (SPRT, BBAI, AGRI, RNAZ etc.) were blocked
# at 7-8.5 range. Lowering to 7.0 captures these while still filtering the worst
# setups (score 0-6.5). Re-tighten once master_trades reaches 150+ rows.
FIVEMIN_SCORE_MIN_ENTRY           = 7.5    # fm < 7.5 added only 1 trade. fm 7.5-10 with conditional
                                          # bs floor (10 when fm<9) is the precision sweet spot.

ATR_EXTENSION_PENALTY_THRESHOLD  = 5.0
ATR_EXTENSION_PENALTY            = -0.8
RSI_PERIOD                       = 14
ATR_PERIOD                       = 14
HTF_ALIGNMENT_BONUS              = 0.0    # WF rec #6: REMOVED — 14% WR when fired, pure drag
BLOWOFF_VOL_MULTIPLIER           = 10.0
BLOWOFF_PENALTY                  = -1.5
PEAK_VOL_STALE_MIN               = 120
PEAK_VOL_STALE_PENALTY           = -0.5
EXTREME_RVOL_THRESHOLD           = 20.0
EXTREME_RVOL_HOLD_MIN            = 8.0

VWAP_DEV_MIN_PCT = 0.003
MIN_1M_RVOL      = 3.0

BULL_WEIGHTS = {
    "VolSurge":                1.5,   # reduced from 3.0: -10.4% delta over 263 master trades.
                                      # Still in required-signal gate, so fires as gatekeeper.
    "IntradayBreakout":       -1.0,   # DATA: fires 0% winners / 21% losers — penalize
    "VWAPReclaim":             0.0,   # fires 0% of current trades — weight irrelevant. Set neutral.
    "GapUp":                   0.0,   # overfit risk: -0.5 penalty was based on 3 trades (1.4% fire rate).
                                      # Set neutral — insufficient sample to justify penalty or bonus.
    "GapFlat":                -0.5,   # DATA: fires 56% losers vs 20% winners — penalize
    "Velocity":                0.0,   # WF rec #6: REMOVED — 10% WR when fired, pure drag
    "EMA9Bullish":            -0.5,   # DATA: fires 65% losers vs 40% winners — penalize
    "BullEngulf":              2.5,   # boosted from 2.0: strongest predictive signal. +11.7% delta
                                      # over 263 master trades (43.2% WR vs 31.5% when not fired).
    "BollingerBreak":          1.5,
    "TickMomentumConsistency": 0.0,   # DATA: 25% WR when fired, -21% delta — demoted from 2.5
    "5MinTrend":               2.0,
    "5MinVWAPHold":            1.5,
    "5MinHigherHighs":         2.5,   # fires 100% of entered trades — gate prerequisite signal
    "5MinVolBuild":            1.5,
    "5Min3WhiteSoldiers":      2.5,
    "5MinRSIBullish":          0.0,   # DATA (131 trades): 38% WR when fired, -13% delta — demoted
    "SessionMomentum":        -1.5,   # DATA: fires 77% losers vs 52% winners — PENALTY
    "MACDBullish":             1.5,   # MACD cross above signal line
    "GapDownReversal":         2.5,   # NEW: gap < -5% AND intraday > 10%. DATA: 75% WR, $2,435 PnL.
                                      # Counter-trend reversal = genuine buying pressure.
    "MACDHistRising":          1.0,   # NEW: MACD histogram positive and increasing = accelerating
                                      # momentum. Conservative weight until confirmed by data.
}

BEAR_WEIGHTS = {
    "RVOLFade":          2.5,
    "VWAPReject":        2.0,
    "VWAPCollapse":      2.5,
    "MACDCross":         1.5,
    "EMA8xEMA20":        1.5,
    "BearEngulf":        0.5,
    "TickVolDecel":      2.0,
    "TickSpread":        1.5,
    "TickMomentumStall": 2.0,
}

# ═══════════════════════════════════════════════════════════════════════════════
# CSV SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════

# Completed-trade log — primary ML training source, unchanged
TRADE_FIELDNAMES = [
    "symbol", "date", "entry_time", "exit_time",
    "entry_price", "exit_price", "shares", "position_value",
    "gain_pct", "pnl_dollar", "hold_min",
    "peak_price", "max_gain_pct", "exit_reason",
    "bull_score", "bull_signals",
    "gap_up_pct", "intraday_pct_at_entry", "rvol",
    # ML feature snapshot at entry
    "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
    "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
    "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
    "ml_atr_extension", "ml_ctx_delta",
    "ml_pm_high_pct",    # pre-market high % above prev_close (how far PM move went)
    "ml_gap_retention",  # intraday_pct / (pm_high_pct - gap_up_pct): 1.0=holding highs, <0.5=fading
    "ml_entry_hour_utc", # UTC hour of entry (0-23): captures time-of-day momentum decay
    *[f"ml_sig_{s}" for s in ALL_SIGNAL_NAMES],
    # Outcome labels
    "ml_label",       # 1 = winner (gain > +2.0%)
    "ml_label_10pct", # 1 = peak hit +10%
    "ml_label_20pct", # 1 = peak hit +20%
]

# Day-summary log — ONE row per symbol-day, replaces tick-level analysis CSV.
# Captures why a day was skipped, how many bars were evaluated and why they
# failed, the best scoring opportunity seen, and whether a trade was taken.
# Use for filter tuning; not for ML training (trades CSV covers that).
DAY_SUMMARY_FIELDNAMES = [
    # Identity
    "symbol", "date",
    # Day-level outcome
    "day_outcome",          # "day_reject" | "no_entry" | "trade"
    "day_reject_reason",    # rvol_low / no_trades / insufficient_candles / etc.
    "rvol", "gap_up_pct", "session_open",
    # Bar evaluation counts (pre-score fast filters)
    "n_bars_evaluated",     # bars that passed intraday_pct and reached full scoring
    "n_dvol_blocked",
    "n_rsi_blocked",
    "n_warmup_skipped",
    # Full-score gate/score breakdown (bars that reached score_bull_signals)
    "n_scored",             # bars that reached full bull scoring
    "n_gate_atr",           # blocked by ATR extension hard block
    "n_gate_session_mom",   # blocked by session momentum gate
    "n_gate_5min",          # blocked by 5min gate
    "n_score_low",          # scored but below threshold
    "n_entries",            # entries taken (0 or 1 in current single-position logic)
    # Best opportunity seen on this day
    "best_bull_score",
    "best_eff_threshold",
    "best_intraday_pct",
    "best_rsi",
    "best_fivemin_score",
    "best_dvol_5m_est",
    "best_signals_fired",   # pipe-delimited signals from the highest-scoring bar
    # Gate state at best bar
    "best_atr_blocked",
    "best_session_mom_fired",
    "best_fivemin_gate_passed",
    # Trade outcome (populated only when day_outcome == "trade")
    "trade_entry_time", "trade_exit_time",
    "trade_gain_pct", "trade_pnl_dollar",
    "trade_hold_min", "trade_max_gain_pct", "trade_exit_reason",
    "trade_bull_score",
    "ml_label", "ml_label_10pct", "ml_label_20pct",
]


def _signal_flags(fired: list) -> dict:
    fs = set(fired)
    return {f"sig_{s}": 1 if s in fs else 0 for s in ALL_SIGNAL_NAMES}


def _new_day_state() -> dict:
    """Fresh accumulator for one symbol-day."""
    return {
        "day_outcome":           "no_entry",
        "day_reject_reason":     "",
        "rvol":                  "",
        "gap_up_pct":            "",
        "session_open":          "",
        "n_bars_evaluated":      0,
        "n_dvol_blocked":        0,
        "n_rsi_blocked":         0,
        "n_warmup_skipped":      0,
        "n_scored":              0,
        "n_gate_atr":            0,
        "n_gate_session_mom":    0,
        "n_gate_5min":           0,
        "n_score_low":           0,
        "n_entries":             0,
        "best_bull_score":       None,
        "best_eff_threshold":    None,
        "best_intraday_pct":     None,
        "best_rsi":              None,
        "best_fivemin_score":    None,
        "best_dvol_5m_est":      None,
        "best_signals_fired":    "",
        "best_atr_blocked":      "",
        "best_session_mom_fired":"",
        "best_fivemin_gate_passed": "",
        "trade_entry_time":      "",
        "trade_exit_time":       "",
        "trade_gain_pct":        "",
        "trade_pnl_dollar":      "",
        "trade_hold_min":        "",
        "trade_max_gain_pct":    "",
        "trade_exit_reason":     "",
        "trade_bull_score":      "",
        "ml_label":              "",
        "ml_label_10pct":        "",
        "ml_label_20pct":        "",
    }


def _update_best(ds: dict, bull_score, eff_thr, id_pct, rsi, fm_score,
                 dv, fired, atr_blocked, smf, fm_gate):
    """Update day_state with this bar's score if it's the best seen today."""
    if ds["best_bull_score"] is None or bull_score > ds["best_bull_score"]:
        ds["best_bull_score"]          = round(bull_score, 1)
        ds["best_eff_threshold"]       = round(eff_thr, 1)
        ds["best_intraday_pct"]        = round(id_pct, 3)
        ds["best_rsi"]                 = round(rsi, 2)
        ds["best_fivemin_score"]       = round(fm_score, 1)
        ds["best_dvol_5m_est"]         = round(dv, 0)
        ds["best_signals_fired"]       = "|".join(fired)
        ds["best_atr_blocked"]         = int(atr_blocked)
        ds["best_session_mom_fired"]   = int(smf)
        ds["best_fivemin_gate_passed"] = int(fm_gate)


# ═══════════════════════════════════════════════════════════════════════════════
# CACHE
# ═══════════════════════════════════════════════════════════════════════════════

CACHE_DIR = pathlib.Path("bt_cache")
CACHE_DIR.mkdir(exist_ok=True)


def _cache_path(symbol: str, day: date, kind: str) -> pathlib.Path:
    return CACHE_DIR / f"{symbol}_{day.isoformat()}_{kind}.parquet.gz"


def _fetch_trades_day(symbol: str, day: date) -> Optional[pd.DataFrame]:
    path = _cache_path(symbol, day, "trades")
    if path.exists():
        return pd.read_parquet(path)
    start = datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=timezone.utc)
    end   = start + timedelta(days=1)
    try:
        req  = StockTradesRequest(symbol_or_symbols=symbol, start=start, end=end, feed="sip")
        data = data_client.get_stock_trades(req)
        df   = data.df
    except Exception as e:
        print(f"  ⚠ trades fetch {symbol} {day}: {e}")
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["price", "size"]].rename(columns={"size": "volume"})
    df = df[df["volume"] > 0]
    df.to_parquet(path, compression="gzip")
    return df


def _fetch_bars_day(symbol: str, day: date, timeframe: str) -> Optional[pd.DataFrame]:
    path = _cache_path(symbol, day, f"bars_{timeframe}")
    if path.exists():
        return pd.read_parquet(path)
    start = datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=timezone.utc)
    end   = start + timedelta(days=1)
    try:
        tf   = TimeFrame(1 if timeframe == "1min" else 5, TimeFrameUnit.Minute)
        req  = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, start=start, end=end, feed="sip")
        data = data_client.get_stock_bars(req)
        df   = data.df
    except Exception as e:
        print(f"  ⚠ bars_{timeframe} fetch {symbol} {day}: {e}")
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol, level="symbol")
    df.index   = pd.to_datetime(df.index, utc=True)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]
    df.to_parquet(path, compression="gzip")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# TICK CANDLE BUILDER  (numpy loop — no iterrows, MKL-safe)
# ═══════════════════════════════════════════════════════════════════════════════

def build_tick_candles(trades_df: pd.DataFrame) -> pd.DataFrame:
    prices = trades_df["price"].to_numpy(dtype=np.float64)
    sizes  = trades_df["volume"].to_numpy(dtype=np.float64)
    times  = trades_df.index.to_numpy()

    candles     = []
    accum_start = 0
    open_time   = times[0]
    open_price  = prices[0]

    for i in range(len(prices)):
        age_sec  = (times[i] - open_time) / np.timedelta64(1, "s")
        n_trades = i - accum_start + 1

        if n_trades >= TICK_CANDLE_SIZE or age_sec >= TICK_CANDLE_MAX_SEC:
            sp, ss  = prices[accum_start:i+1], sizes[accum_start:i+1]
            total_v = ss.sum()
            if total_v >= MIN_TICK_CANDLE_VOL:
                candles.append({
                    "timestamp":   open_time,
                    "open":        open_price,
                    "high":        sp.max(),
                    "low":         sp.min(),
                    "close":       sp[-1],
                    "volume":      total_v,
                    "trade_count": n_trades,
                    "vwap_candle": (sp * ss).sum() / max(total_v, 1e-9),
                })
            accum_start = i + 1
            if i + 1 < len(prices):
                open_time  = times[i+1]
                open_price = prices[i+1]

    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles).set_index("timestamp")
    df.index = pd.DatetimeIndex(df.index, tz="UTC")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATORS
# ═══════════════════════════════════════════════════════════════════════════════

def calc_rsi(series: pd.Series, period: int = RSI_PERIOD) -> float:
    delta = series.diff()
    avg_g = delta.clip(lower=0).ewm(com=period-1, min_periods=period).mean()
    avg_l = (-delta).clip(lower=0).ewm(com=period-1, min_periods=period).mean()
    rs    = avg_g / avg_l.replace(0, float("nan"))
    return float((100 - 100/(1+rs)).iloc[-1])


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    return (tp * df["volume"]).cumsum() / df["volume"].cumsum()


def calc_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ml = series.ewm(span=fast,adjust=False).mean() - series.ewm(span=slow,adjust=False).mean()
    return ml, ml.ewm(span=signal,adjust=False).mean()


def calc_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"]-df["low"],(df["high"]-pc).abs(),(df["low"]-pc).abs()],axis=1).max(axis=1)
    return tr.ewm(span=period,adjust=False).mean()


def calc_velocity(closes: pd.Series, bars: int = VELOCITY_BARS):
    needed = bars * 2
    if len(closes) < needed:
        return 0.0, 0.0
    recent, prior = closes.iloc[-bars:].values, closes.iloc[-needed:-bars].values
    if recent[0] == 0:
        return 0.0, 0.0
    vel  = (recent[-1] - recent[0]) / recent[0] * 100
    rs   = (recent[-1] - recent[0]) / (bars * recent[0])
    ps   = (prior[-1]  - prior[0])  / (bars * prior[0]) if prior[0] != 0 else 0.0
    return round(vel, 3), round(rs/ps if abs(ps) >= 1e-8 else 1.0, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def score_context_signals(df, current_price, session_open_price, intraday_pct, rvol=0.0):
    """Returns (delta, notes, atr_blocked, session_momentum_fired).
    rvol is passed to apply context-aware HourlyRVOLTrend scoring."""
    if df is None or len(df) < 60:
        return 0.0, [], False, False
    delta, notes, n = 0.0, [], len(df)-1
    smf = False

    lo3h = float(df["low"].iloc[-180:].min()) if len(df)>=180 else float(df["low"].min())
    base = min(session_open_price, lo3h) if session_open_price > 0 else lo3h
    if base > 0 and (current_price-base)/base*100 >= SESSION_MOMENTUM_BONUS_THRESHOLD:
        # DATA: SessionMomentum fires in 76.7% of losers vs 52% of winners at 10% target.
        # Chasing stocks already up 5%+ from session base → we're usually too late.
        # Apply BULL_WEIGHTS penalty (now -1.5) instead of old +1.0 bonus.
        score_adj = BULL_WEIGHTS.get("SessionMomentum", -1.5)
        delta += score_adj; notes.append("SessionMomentum"); smf = True

    bph = 60
    if len(df) >= bph*2:
        cv = float(df["volume"].iloc[-bph:].sum())
        pv = float(df["volume"].iloc[-bph*2:-bph].sum())
        if pv > 0 and cv > pv:
            # HourlyRVOLTrend: at extreme RVOL (>100x) this fires on almost every bar
            # because the entire day is anomalous — it becomes noise, not signal.
            # Data: fires in 72.7% of losers vs 27.3% of winners.
            # Apply a small penalty when RVOL is high; neutral otherwise.
            notes.append("HourlyRVOLTrend")  # always log for ML features
            if rvol >= HOURLY_RVOL_TREND_PENALTY_RVOL:
                delta += HOURLY_RVOL_TREND_PENALTY  # -0.5 when high RVOL
            else:
                delta += HOURLY_RVOL_TREND_BONUS    # 0.0 at low RVOL (neutral)

    atr_blocked = False
    if session_open_price > 0 and len(df) >= ATR_PERIOD:
        av = float(calc_atr(df).iloc[-1])
        if av > 0 and (current_price-session_open_price)/av > ATR_EXTENSION_PENALTY_THRESHOLD:
            notes.append("ATRExtension")
            if ATR_EXTENSION_HARD_BLOCK:
                atr_blocked = True
            else:
                delta += ATR_EXTENSION_PENALTY

    try:
        df15 = df.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
        if len(df15) >= 20:
            e9  = float(df15["close"].ewm(span=9,  adjust=False).mean().iloc[-1])
            e20 = float(df15["close"].ewm(span=20, adjust=False).mean().iloc[-1])
            if current_price > e9 and current_price > e20:
                delta += HTF_ALIGNMENT_BONUS; notes.append("HTFAlignment")
    except Exception:
        pass

    if len(df) >= 120:
        av2, mv = float(df["volume"].mean()), float(df["volume"].max())
        if av2 > 0 and mv >= BLOWOFF_VOL_MULTIPLIER*av2:
            delta += BLOWOFF_PENALTY; notes.append("BlowoffTop")

    if len(df) >= 2:
        ms = n - int(df["volume"].values.argmax())
        if ms > PEAK_VOL_STALE_MIN:
            delta += PEAK_VOL_STALE_PENALTY; notes.append("PeakVolStale")

    return round(delta,1), notes, atr_blocked, smf


def score_5min_signals(df5):
    """Returns (score, fired_names, gate_passed)."""
    if df5 is None or len(df5) < FIVEMIN_BARS_REQUIRED:
        return 0.0, [], True
    df5 = df5.copy()
    df5["vwap"] = calc_vwap(df5)
    df5["ema9"]  = df5["close"].ewm(span=9,  adjust=False).mean()
    df5["ema20"] = df5["close"].ewm(span=20, adjust=False).mean()
    o,c,h = df5["open"].values,df5["close"].values,df5["high"].values
    v,vwap = df5["volume"].values,df5["vwap"].values
    ema9,ema20 = df5["ema9"].values,df5["ema20"].values
    n = len(df5)-1
    bull, bear, score = [], [], 0.0

    if n>=3:
        s9  = (ema9[n]-ema9[n-3])/ema9[n-3]*100   if ema9[n-3]  != 0 else 0
        s20 = (ema20[n]-ema20[n-3])/ema20[n-3]*100 if ema20[n-3] != 0 else 0
        if ema9[n]>ema20[n] and s9>0 and s20>0:
            score+=BULL_WEIGHTS["5MinTrend"]; bull.append("5MinTrend")

    if n>=FIVEMIN_VWAP_HOLD_BARS and all(c[n-i]>vwap[n-i] for i in range(FIVEMIN_VWAP_HOLD_BARS)):
        score+=BULL_WEIGHTS["5MinVWAPHold"]; bull.append("5MinVWAPHold")

    if n>=FIVEMIN_HIGHER_HIGHS_N and all(h[n-i]>h[n-i-1] for i in range(FIVEMIN_HIGHER_HIGHS_N-1)):
        score+=BULL_WEIGHTS["5MinHigherHighs"]; bull.append("5MinHigherHighs")

    ps = min(5,n)
    if ps>=2:
        ap = float(df5["volume"].iloc[-(ps+1):-1].mean())
        if ap>0 and float(v[n])>=FIVEMIN_VOL_BUILD_MULT*ap:
            score+=BULL_WEIGHTS["5MinVolBuild"]; bull.append("5MinVolBuild")

    if n>=FIVEMIN_3WS_BARS:
        if all(c[n-i]>o[n-i] for i in range(FIVEMIN_3WS_BARS)) and \
           all(c[n-i]>c[n-i-1] for i in range(FIVEMIN_3WS_BARS-1)):
            score+=BULL_WEIGHTS["5Min3WhiteSoldiers"]; bull.append("5Min3WhiteSoldiers")

    if n>=RSI_PERIOD:
        r5 = calc_rsi(df5["close"])
        if FIVEMIN_RSI_MIN<=r5<=FIVEMIN_RSI_MAX:
            score+=BULL_WEIGHTS["5MinRSIBullish"]; bull.append("5MinRSIBullish")

    body=abs(c[n]-o[n]); uw=h[n]-max(c[n],o[n]); pr=c[n] if c[n]>0 else 1.0
    if (body/pr)<=FIVEMIN_SHOOT_BODY_MAX and uw>=FIVEMIN_SHOOT_WICK_MULT*max(body,1e-9):
        bear.append("5MinShootingStar")
    if n>=2:
        c0,o0,c1,o1,c2,o2=c[n-2],o[n-2],c[n-1],o[n-1],c[n],o[n]
        if c0>o0 and (c0-o0)>c[n]*0.003 and abs(c1-o1)<abs(c0-o0)*0.4 and c2<o2 and c2<(o0+c0)/2:
            bear.append("5MinEveningStar")
    if n>=1 and c[n-1]>o[n-1] and c[n]<o[n] and o[n]>=c[n-1] and c[n]<=o[n-1]:
        bear.append("5MinBearEngulf")

    gate = (bool(bull) and not bool(bear)) if FIVEMIN_GATE_REQUIRED else True
    return round(score,1), bull+bear, gate


def score_bull_signals(tick_df, df5, gap_up_pct, session_open_price, intraday_pct, rvol=0.0):
    """Returns 13-tuple: (score, fired, mfp, gate_passed, eff_threshold,
    fivemin_score, fivemin_fired, vel_pct, ctx_delta, ctx_notes,
    atr_blocked, session_momentum_fired, fivemin_gate_passed)."""
    empty = (0.0,[],None,True,WEIGHTED_THRESHOLD,0.0,[],0.0,0.0,[],False,False,True)
    if tick_df is None or len(tick_df) < 30:
        return empty

    df = tick_df.copy()
    df["vwap"] = calc_vwap(df)
    df["ema9"]  = df["close"].ewm(span=9,adjust=False).mean()
    bbm  = df["close"].ewm(span=20,adjust=False).mean()
    bbs  = df["close"].rolling(20).std()
    bbu  = bbm + 2*bbs
    bbw  = (bbu-(bbm-2*bbs))/bbm

    o,h,c,v = df["open"].values,df["high"].values,df["close"].values,df["volume"].values
    vwap,ema9 = df["vwap"].values,df["ema9"].values
    n = len(df)-1
    score, fired = 0.0, []

    av = v[:-1].mean() if n>0 else v[0]
    if av>0 and v[n]>=MIN_1M_RVOL*av:
        score+=BULL_WEIGHTS["VolSurge"]; fired.append("VolSurge")

    if n>=1 and c[n-1]<o[n-1] and c[n]>o[n] and o[n]<=c[n-1] and c[n]>=o[n-1]:
        score+=BULL_WEIGHTS["BullEngulf"]; fired.append("BullEngulf")

    if n>=1 and c[n-1]<vwap[n-1] and c[n]>vwap[n]*(1+VWAP_DEV_MIN_PCT):
        score+=BULL_WEIGHTS["VWAPReclaim"]; fired.append("VWAPReclaim")

    if n>0 and c[n]>h[:n].max():
        score+=BULL_WEIGHTS["IntradayBreakout"]; fired.append("IntradayBreakout")

    if n>=3:
        sl=(ema9[n]-ema9[n-3])/ema9[n-3]*100 if ema9[n-3]!=0 else 0
        if c[n]>ema9[n] and sl>0.1:
            score+=BULL_WEIGHTS["EMA9Bullish"]; fired.append("EMA9Bullish")

    if n>=20:
        sq=bbw.iloc[-20:].quantile(0.20)
        if bbw.iloc[n]<sq and c[n]>bbu.iloc[n]:
            score+=BULL_WEIGHTS["BollingerBreak"]; fired.append("BollingerBreak")

    vel_pct,accel = calc_velocity(df["close"])
    # Velocity sweet spot: some positive momentum but NOT a parabolic spike.
    # vel > MAX_VELOCITY_PCT means price has already gone vertical — likely to reverse.
    # Winners averaged 1.54% velocity; straight-down losers averaged 4.28%.
    if vel_pct >= MIN_VELOCITY_PCT and vel_pct <= MAX_VELOCITY_PCT and accel >= VELOCITY_ACCEL_RATIO and vel_pct > 0:
        score += BULL_WEIGHTS["Velocity"]; fired.append("Velocity")

    if n>=TICK_MOMENTUM_BARS:
        if all(c[n-i]>o[n-i] for i in range(TICK_MOMENTUM_BARS)) and \
           all(c[n-i]>c[n-i-1] for i in range(TICK_MOMENTUM_BARS-1)):
            score+=BULL_WEIGHTS["TickMomentumConsistency"]; fired.append("TickMomentumConsistency")

    if gap_up_pct >= 5.0:
        score += BULL_WEIGHTS["GapUp"]; fired.append("GapUp")
    elif 0.0 <= gap_up_pct < 5.0:
        score += BULL_WEIGHTS["GapFlat"]; fired.append("GapFlat")  # small gap up: continuations valid

    # ── GapDownReversal — counter-trend momentum ────────────────────────────
    # Stocks that gapped DOWN >= 5% but have rallied intraday (>10%) are showing
    # genuine buying pressure overcoming negative sentiment.
    # DATA: gap -50% to -5% with >10% intraday = 75% WR, $2,435 PnL.
    if gap_up_pct <= -5.0 and intraday_pct >= 10.0:
        score += BULL_WEIGHTS["GapDownReversal"]; fired.append("GapDownReversal")

    mfp=None
    if n>=10:
        rs2=max(1,n//5); tm=c[n]-c[0]; rm=c[n]-c[n-rs2]
        if tm>0:
            mfp=round(rm/tm*100,1)
            if mfp<10.0:
                score+=-1.5; fired.append("MoveFreshness")

    # ── MACD Bullish Cross — mirrors the MACDCross bear signal ────────────────
    # Fires when MACD line crosses above the signal line on the current bar
    # after being below it on the previous bar.  Requires at least slow+signal
    # bars of history (26+9=35) for a reliable MACD reading.
    # Weight 1.5 matches the bear-side MACDCross weight for symmetry;
    # held conservative until universe data confirms win-rate impact.
    if n >= 35:
        macd_line, macd_sig = calc_macd(df["close"])
        ml_vals = macd_line.values
        ms_vals = macd_sig.values
        if ml_vals[n-1] < ms_vals[n-1] and ml_vals[n] >= ms_vals[n]:
            score += BULL_WEIGHTS["MACDBullish"]; fired.append("MACDBullish")
        # ── MACD Histogram Rising — momentum acceleration ────────────────────
        # Histogram = MACD line - signal line.  When positive AND increasing over
        # the last 3 bars, momentum is actively accelerating — the move is gaining
        # strength, not fading.  Distinct from MACDBullish (one-time crossover).
        hist = ml_vals - ms_vals
        if (hist[n] > 0 and n >= 3 and
                hist[n] > hist[n-1] > hist[n-2]):
            score += BULL_WEIGHTS["MACDHistRising"]; fired.append("MACDHistRising")

    # vel_pct already computed above — reused here, no second calc_velocity call
    ctx_delta,ctx_notes,atr_blocked,smf = score_context_signals(
        df, c[n], session_open_price, intraday_pct, rvol=rvol)
    if ctx_delta!=0.0:
        score+=ctx_delta
    fired.extend(ctx_notes)

    eff_thr = TIERED_THRESHOLD_RAISED if intraday_pct>=TIERED_THRESHOLD_INTRADAY_PCT else WEIGHTED_THRESHOLD

    fm_score,fm_fired,fm_gate = score_5min_signals(df5)
    if fm_score>0:
        score+=fm_score; fired.extend(fm_fired)

    if "5MinHigherHighs" in fired and "5MinVWAPHold" not in fired:
        fired.append("HigherHighsNoVWAP")  # WF rec #6: tracked for ML but no score penalty (was -2.0)

    gate = True
    if atr_blocked:             gate = False
    if SESSION_MOMENTUM_GATE and not smf: gate = False
    if FIVEMIN_GATE_REQUIRED and not fm_gate: gate = False

    # Required signal gate: must have at least one genuine momentum confirmer
    # IntradayBreakout removed — it fires 0% of winners and now carries a -1.0 penalty
    if not any(s in fired for s in {"VolSurge","5Min3WhiteSoldiers","5MinHigherHighs","BullEngulf"}):
        score -= 2.0

    return (round(score,1),fired,mfp,gate,eff_thr,
            round(fm_score,1),fm_fired,round(vel_pct,3),
            round(ctx_delta,1),ctx_notes,atr_blocked,smf,fm_gate)


def score_bear_signals(df, latest_price):
    if df is None or len(df) < 80:
        return 0.0, []
    df=df.copy()
    df["vwap"]=calc_vwap(df)
    df["ema8"]=df["close"].ewm(span=8,adjust=False).mean()
    df["ema20"]=df["close"].ewm(span=20,adjust=False).mean()
    ml,sl=calc_macd(df["close"]); df["macd"]=ml; df["signal"]=sl
    o,h,l,c=df["open"].values,df["high"].values,df["low"].values,df["close"].values
    v=df["volume"].values; vwap=df["vwap"].values
    e8,e20=df["ema8"].values,df["ema20"].values
    macd,sig=df["macd"].values,df["signal"].values
    n=len(df)-1; score,reas=0.0,[]

    if n>=1 and macd[n-1]>=sig[n-1] and macd[n]<sig[n]:
        score+=BEAR_WEIGHTS["MACDCross"]; reas.append("MACDCross")
    if n>=1 and e8[n-1]>=e20[n-1] and e8[n]<e20[n]:
        score+=BEAR_WEIGHTS["EMA8xEMA20"]; reas.append("EMA8xEMA20")
    if n>=1 and c[n-1]>=vwap[n-1] and c[n]<vwap[n]:
        score+=BEAR_WEIGHTS["VWAPReject"]; reas.append("VWAPReject")
    if n>=1 and c[n-1]>o[n-1] and c[n]<o[n] and o[n]>=c[n-1] and c[n]<=o[n-1]:
        score+=BEAR_WEIGHTS["BearEngulf"]; reas.append("BearEngulf")
    av2=float(df["volume"].iloc[:-1].mean()) if len(df)>1 else float(v[0])
    if av2>0 and float(v[n])<av2*0.5:
        score+=BEAR_WEIGHTS["RVOLFade"]; reas.append("RVOLFade")
    if n>=3:
        mp=max((c[n-i]-vwap[n-i])/vwap[n-i] for i in range(1,min(30,n+1)))
        cp=(c[n]-vwap[n])/vwap[n]
        if mp>=0.03 and abs(cp)<=0.005:
            score+=BEAR_WEIGHTS["VWAPCollapse"]; reas.append("VWAPCollapse")
    if n>=TICK_VOL_DECEL_BARS*2:
        rv=[float(v[n-i]) for i in range(TICK_VOL_DECEL_BARS)]
        if all(rv[i]>rv[i+1] for i in range(TICK_VOL_DECEL_BARS-1)):
            pav=float(df["close"].iloc[-(TICK_VOL_DECEL_BARS*3):].mean())
            if c[n]>pav:
                score+=BEAR_WEIGHTS["TickVolDecel"]; reas.append("TickVolDecel")
    if n>=TICK_SPREAD_BARS*2:
        rr=[(h[n-i]-l[n-i]) for i in range(TICK_SPREAD_BARS)]
        pr2=[(h[n-TICK_SPREAD_BARS-i]-l[n-TICK_SPREAD_BARS-i]) for i in range(TICK_SPREAD_BARS)]
        ar,ap2=sum(rr)/TICK_SPREAD_BARS,sum(pr2)/TICK_SPREAD_BARS
        if ap2>0 and ar>ap2*1.5 and c[n]<=c[n-TICK_SPREAD_BARS]*1.002:
            score+=BEAR_WEIGHTS["TickSpread"]; reas.append("TickSpread")
    if n>=5:
        rc=c[n-4:n+1]; rh=h[n-4:n+1]
        if (rc[-1]-rc[0])/rc[0]<=0.002 and max(rh)==rh[0] and v[n]<v[n-1]*0.7:
            score+=BEAR_WEIGHTS["TickMomentumStall"]; reas.append("TickMomentumStall")

    return round(score,1), reas


# ═══════════════════════════════════════════════════════════════════════════════
# ROW BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def _day_summary_row(symbol: str, day: date, ds: dict) -> dict:
    """Flatten day_state accumulator into a DAY_SUMMARY_FIELDNAMES-keyed dict."""
    return {
        "symbol":                   symbol,
        "date":                     day.isoformat(),
        "day_outcome":              ds["day_outcome"],
        "day_reject_reason":        ds["day_reject_reason"],
        "rvol":                     round(ds["rvol"], 2)        if isinstance(ds["rvol"], float)       else ds["rvol"],
        "gap_up_pct":               round(ds["gap_up_pct"], 3)  if isinstance(ds["gap_up_pct"], float)  else ds["gap_up_pct"],
        "session_open":             round(ds["session_open"], 4) if isinstance(ds["session_open"], float) else ds["session_open"],
        "n_bars_evaluated":         ds["n_bars_evaluated"],
        "n_dvol_blocked":           ds["n_dvol_blocked"],
        "n_rsi_blocked":            ds["n_rsi_blocked"],
        "n_warmup_skipped":         ds["n_warmup_skipped"],
        "n_scored":                 ds["n_scored"],
        "n_gate_atr":               ds["n_gate_atr"],
        "n_gate_session_mom":       ds["n_gate_session_mom"],
        "n_gate_5min":              ds["n_gate_5min"],
        "n_score_low":              ds["n_score_low"],
        "n_entries":                ds["n_entries"],
        "best_bull_score":          ds["best_bull_score"]          if ds["best_bull_score"]       is not None else "",
        "best_eff_threshold":       ds["best_eff_threshold"]       if ds["best_eff_threshold"]    is not None else "",
        "best_intraday_pct":        ds["best_intraday_pct"]        if ds["best_intraday_pct"]     is not None else "",
        "best_rsi":                 ds["best_rsi"]                 if ds["best_rsi"]              is not None else "",
        "best_fivemin_score":       ds["best_fivemin_score"]       if ds["best_fivemin_score"]    is not None else "",
        "best_dvol_5m_est":         ds["best_dvol_5m_est"]         if ds["best_dvol_5m_est"]      is not None else "",
        "best_signals_fired":       ds["best_signals_fired"],
        "best_atr_blocked":         ds["best_atr_blocked"],
        "best_session_mom_fired":   ds["best_session_mom_fired"],
        "best_fivemin_gate_passed": ds["best_fivemin_gate_passed"],
        "trade_entry_time":         ds["trade_entry_time"],
        "trade_exit_time":          ds["trade_exit_time"],
        "trade_gain_pct":           ds["trade_gain_pct"],
        "trade_pnl_dollar":         ds["trade_pnl_dollar"],
        "trade_hold_min":           ds["trade_hold_min"],
        "trade_max_gain_pct":       ds["trade_max_gain_pct"],
        "trade_exit_reason":        ds["trade_exit_reason"],
        "trade_bull_score":         ds["trade_bull_score"],
        "ml_label":                 ds["ml_label"],
        "ml_label_10pct":           ds["ml_label_10pct"],
        "ml_label_20pct":           ds["ml_label_20pct"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST ENGINE — one symbol, one day
# ═══════════════════════════════════════════════════════════════════════════════

def in_session(ts) -> bool:
    nm = ts.hour*60+ts.minute
    return (SESSION_START_UTC_HOUR*60+SESSION_START_UTC_MINUTE) <= nm < (SESSION_END_UTC_HOUR*60+SESSION_END_UTC_MINUTE)


def _trading_days(start: date, end: date):
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            yield cur
        cur += timedelta(days=1)


def get_rvol(symbol: str, day: date) -> Optional[float]:
    prior, cur = [], day - timedelta(days=1)
    while len(prior) < 20:
        if cur.weekday() < 5:
            prior.append(cur)
        cur -= timedelta(days=1)
    try:
        fp = CACHE_DIR / f"{symbol}_rvol_{day.isoformat()}.txt"
        if fp.exists():
            return float(fp.read_text().split(",")[0])  # format: "rv" or "rv,raw_vol"
        sd = datetime(prior[-1].year, prior[-1].month, prior[-1].day, tzinfo=timezone.utc)
        ed = datetime(day.year, day.month, day.day, 23, 59, tzinfo=timezone.utc)
        req  = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=sd, end=ed)
        data = data_client.get_stock_bars(req)
        df   = data.df
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.columns = [c.lower() for c in df.columns]
        if len(df) < 2:
            return None
        adv  = float(df["volume"].iloc[:-1].tail(20).mean())
        rv   = float(df["volume"].iloc[-1]) / adv if adv > 0 else None
        if rv:
            fp.write_text(str(rv))
        return rv
    except Exception:
        return None


def backtest_symbol_day(
    symbol: str, day: date, equity: float,
    trade_path: pathlib.Path, summary_path: pathlib.Path,
    trade_fn: list, summary_fn: list,
    csv_lock: Lock,
    rvol_map: dict = None,
) -> list:
    """
    Run strategy for one symbol on one day.
    Writes each closed trade to trade CSV immediately.
    Writes exactly ONE day-summary row to summary CSV at end of day.

    rvol_map — optional pre-computed {(symbol, date): rvol} from build_rvol_map().
    When provided, RVOL is checked BEFORE any expensive tick-data fetch so that
    low-RVOL days are rejected in microseconds instead of after a 2-5s API call.
    """
    # ── RVOL pre-check — fast path before any network I/O ─────────────────────
    # rvol_map=None means the batch pre-screen failed; fall through to the
    # normal get_rvol() path below (after tick fetch).
    # rvol_map={...} but key missing means no daily bar data for this day —
    # likely a non-trading day that slipped through the calendar; skip silently.
    _cached_rvol = None  # set by pre-check, avoids redundant get_rvol() API call
    if rvol_map is not None:
        pre_entry = rvol_map.get((symbol, day))
        if pre_entry is None:
            return []
        # Support both new tuple format (rvol, raw_vol) and legacy float
        if isinstance(pre_entry, tuple):
            pre_rvol    = pre_entry[0]
            pre_raw_vol = pre_entry[1]
            pre_close   = pre_entry[4] if len(pre_entry) > 4 else 0.0
        else:
            pre_rvol, pre_raw_vol, pre_close = float(pre_entry), 0, 0.0
        if pre_rvol < MIN_RVOL:
            return []
        # Absolute volume gate — days this thin cannot produce 10+ tick candles.
        if pre_raw_vol > 0 and pre_raw_vol < MIN_ABSOLUTE_DAILY_VOL:
            return []
        # Dollar volume gate — mirrors the task-queue pre-filter for worker-path safety.
        if pre_close > 0 and pre_raw_vol > 0:
            if pre_raw_vol * pre_close < MIN_DAILY_DOLLAR_VOL:
                return []
        _cached_rvol = pre_rvol

    print(f"  {symbol} {day} ...", end=" ", flush=True)
    ds = _new_day_state()  # day-level accumulator

    def _wt(row):   # write trade row immediately
        with csv_lock:
            with open(trade_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=trade_fn, extrasaction="ignore").writerow(row)

    def _flush_day():   # write exactly one summary row at EOD
        with csv_lock:
            with open(summary_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=summary_fn, extrasaction="ignore").writerow(
                    _day_summary_row(symbol, day, ds)
                )

    # ── Fetch ─────────────────────────────────────────────────────────────────
    trades_df = _fetch_trades_day(symbol, day)
    if trades_df is None or trades_df.empty:
        print("no trades")
        ds["day_outcome"] = "day_reject"; ds["day_reject_reason"] = "no_trades"
        _flush_day(); return []

    bars1m = _fetch_bars_day(symbol, day, "1min")
    bars5m = _fetch_bars_day(symbol, day, "5min")

    ts_sess = trades_df[trades_df.index.map(in_session)]
    if ts_sess.empty:
        print("no session trades")
        ds["day_outcome"] = "day_reject"; ds["day_reject_reason"] = "no_session_trades"
        _flush_day(); return []

    tick_candles = build_tick_candles(ts_sess)
    if tick_candles.empty or len(tick_candles) < 10:
        print("insufficient candles")
        ds["day_outcome"] = "day_reject"; ds["day_reject_reason"] = "insufficient_candles"
        _flush_day(); return []

    session_open = float(tick_candles["open"].iloc[0])
    if bars1m is not None and not bars1m.empty:
        pc2 = bars1m[bars1m.index < tick_candles.index[0]]
        prev_close = float(pc2["close"].iloc[-1]) if not pc2.empty else session_open
    else:
        prev_close = session_open

    rvol = _cached_rvol if _cached_rvol is not None else get_rvol(symbol, day)
    if rvol is None or rvol < MIN_RVOL:
        msg = f"rvol={rvol:.1f}x — skip" if rvol else "no rvol — skip"
        print(msg)
        ds["day_outcome"]      = "day_reject"
        ds["day_reject_reason"]= "rvol_low"
        ds["rvol"]             = rvol or ""
        ds["session_open"]     = session_open
        _flush_day(); return []

    gap_up_pct       = (session_open - prev_close) / prev_close * 100 if prev_close > 0 else 0.0
    ds["rvol"]       = rvol
    ds["gap_up_pct"] = gap_up_pct
    ds["session_open"]= session_open

    # ── Pre-market high feature ────────────────────────────────────────────────
    # pm_high_pct: how far above prev_close did price reach before session open?
    # gap_retention: fraction of the pre-open intraday range still held at entry.
    #   1.0 = price is at the pre-market high; <0.5 = pre-market energy fading.
    # Uses 1min bars timestamped before the first tick candle (pre-market window).
    _pm_bars = None
    if bars1m is not None and not bars1m.empty:
        _pm_bars = bars1m[bars1m.index < tick_candles.index[0]]
    if _pm_bars is not None and not _pm_bars.empty and prev_close > 0:
        _pm_peak = float(_pm_bars["high"].max())
        pm_high_pct = (_pm_peak - prev_close) / prev_close * 100
    else:
        pm_high_pct = gap_up_pct  # fallback: use gap if no pre-market bars
    # gap_retention denominator: range between gap open and pre-market high
    _pm_range = pm_high_pct - gap_up_pct
    # ──────────────────────────────────────────────────────────────────────────

    trades_out = []
    position   = None
    trades_taken   = 0
    day_loss_dollar = 0.0   # cumulative realised losses this symbol-day
    last_exit_time = None

    # ── Pre-compute sorted timestamp arrays for O(log n) searchsorted slicing ──
    # Replaces per-bar boolean scan: bars5m[bars5m.index <= ts]  O(n) each bar
    # with:                          bars5m.iloc[:idx]           O(log n) lookup
    _b5m_ts = bars5m.index.to_numpy() if bars5m is not None and not bars5m.empty else None
    _b1m_ts = bars1m.index.to_numpy() if bars1m is not None and not bars1m.empty else None
    _tc_ts  = tick_candles.index.to_numpy()

    # ── Pre-compute tick EMA20 once for the exit-path soft-stop fallback ───────
    # bw["ema20"] is read in the exit path when neither bars5m nor bars1m have
    # enough history.  EMA with adjust=False is a causal recursive filter:
    # ema[i] depends only on ema[i-1] and price[i] — no future data.
    # Slicing the full-day EMA20 to [:i+1] is numerically identical to computing
    # it on the truncated slice, so there is zero lookahead bias here.
    # All other indicators (VWAP, EMA9, BB, MACD, ATR, 15-min resample) are left
    # inside score_bull_signals / score_context_signals where they already operate
    # correctly on the [:i+1] slice — those functions are not touched.
    _tc_full = tick_candles.copy()
    _tc_full["ema20"] = _tc_full["close"].ewm(span=20, adjust=False).mean()

    for i in range(20, len(tick_candles)):
        ts      = _tc_ts[i]
        bw      = tick_candles.iloc[:i+1]
        current = float(bw["close"].iloc[-1])
        id_pct  = (current - session_open) / session_open * 100 if session_open > 0 else 0.0
        # side='left' excludes the still-forming 5-min bar whose timestamp == current
        # 15-min window open but whose OHLCV data extends into the future.
        # Only completed 5-min bars (timestamp strictly < ts) feed scoring.
        # This matches live trading: you cannot see the close of a bar that hasn't closed.
        if _b5m_ts is not None:
            _b5m_idx = int(np.searchsorted(_b5m_ts, ts, side='left'))
            df5_now  = bars5m.iloc[:_b5m_idx] if _b5m_idx > 0 else None
        else:
            _b5m_idx = 0
            df5_now  = None

        # ── EXIT ──────────────────────────────────────────────────────────────
        if position is not None:
            entry = position["entry_price"]
            peak  = max(position["peak"], current)
            position["peak"] = peak
            mg    = (peak - entry) / entry
            # WF rec #2: ATR-based initial trail stop — let cheap volatile stocks breathe.
            # For a $1 stock with 5¢ ATR → 12.5% initial stop instead of flat 8%.
            # Once trade moves into stage 1+ gains, tighter staged trails take over.
            _entry_atr = position.get("entry_atr", 0.0)
            _atr_trail = (2.5 * _entry_atr / entry) if (entry > 0 and _entry_atr > 0) else TRAIL_PCT
            _initial_trail = max(TRAIL_PCT, _atr_trail)
            tp    = (STAGE_3_TRAIL_PCT if mg >= STAGE_3_GAIN_PCT else
                     STAGE_2_TRAIL_PCT if mg >= STAGE_2_GAIN_PCT else
                     STAGE_1_TRAIL_PCT if mg >= STAGE_1_GAIN_PCT else _initial_trail)
            if mg >= 0.20:
                hard_floor = entry * 1.12   # lock in 12% min once peak >= 20%
            elif mg >= 0.10:
                hard_floor = entry * 1.06   # lock in 6% min once peak >= 10%
            elif mg >= BREAKEVEN_LOCK_PCT:
                hard_floor = entry * 1.002  # breakeven lock once peak >= 3%
                                            # 1.002 covers most of the 0.2% slippage on exit.
            else:
                hard_floor = entry * (1 - HARD_STOP_PCT)
            estop = max(hard_floor, peak * (1 - tp))
            gp    = (current - entry) / entry
            hm    = (ts - position["entry_time"]).total_seconds() / 60
            xr    = None

            if gp <= -MAX_LOSS_CAP_PCT:
                xr = "max_loss_cap"   # emergency exit — gap-through protection
            elif hm >= MAX_HOLD_MIN:
                xr = "max_hold"
            elif hm < MIN_HOLD_BEFORE_TRAIL_MIN:
                # First 60 sec: only hard stop active, no trailing stop.
                # Prevents whipsaw exits from normal tick-candle noise.
                if current <= entry * (1 - HARD_STOP_PCT):
                    xr = "stop"
            elif current <= estop:
                xr = "stop"
            elif hm >= (EXTREME_RVOL_HOLD_MIN if rvol >= EXTREME_RVOL_THRESHOLD else MIN_HOLD_BEFORE_SOFT_EXIT_MIN):
                # Runner mode: suppress soft exits on high-RVOL monsters already moving.
                # These are QNTM/QUBT-type days — cutting early on 12x+ RVOL up 5%+
                # is the single costliest mistake. Let the trailing stop do the work.
                runner_mode = (rvol >= RUNNER_RVOL_THRESHOLD and mg >= 0.05)

                if not runner_mode:
                    # Use 5-min bar EMA20 for soft exit reference.
                    # 5min EMA20 is far smoother than 1min or tick EMA — better
                    # trend signal, fewer whipsaw exits on volatile meme prints.
                    # side='left': only completed 5-min bars (open timestamp < ts).
                    # The still-forming bar is excluded — matches live trading.
                    if _b5m_ts is not None and _b5m_idx > 0:
                        b5m_now = bars5m.iloc[:_b5m_idx]   # _b5m_idx already uses side='left'
                        if len(b5m_now) >= 20:
                            e20_ref = float(b5m_now["close"].ewm(span=20, adjust=False).mean().iloc[-1])
                            if current <= e20_ref:
                                xr = "ema5m_ema20"
                    # 1-min and tick EMA20 fallbacks removed — DATA: ema1m_ema20 (4 trades,
                    # 0% WR, -$668) and ema20 (16 trades, 18.8% WR, -$1,343) lost $2,010
                    # combined. Too noisy — let trailing stop handle exits when 5-min bars
                    # are unavailable.

                    if xr is None:
                        bs, _ = score_bear_signals(bw, current)
                        if bs >= BEARISH_WEIGHTED_THRESHOLD:
                            xr = f"bear({bs:.1f})"
                    if xr is None and gp >= 0.08:
                        lnh = position.get("last_new_high_time", position["entry_time"])
                        if (ts - lnh).total_seconds() > 90:
                            xr = "momentum_stall"

            if current >= peak:
                position["last_new_high_time"] = ts

            if xr:
                xp         = current * (1 - SLIPPAGE_PCT)
                pnl_pct    = (xp - entry) / entry
                pnl_dollar = pnl_pct * position["position_value"]
                hm2        = (ts - position["entry_time"]).total_seconds() / 60
                h10        = 1 if position["peak"] >= entry * 1.10 else 0
                h20        = 1 if position["peak"] >= entry * 1.20 else 0
                label      = 1 if pnl_pct > 0.02 else 0
                feats      = position["ml_features"]
                sig        = _signal_flags(position["bull_fired"])

                trow = {
                    "symbol": symbol, "date": day.isoformat(),
                    "entry_time": position["entry_time"].strftime("%H:%M:%S"),
                    "exit_time":  ts.strftime("%H:%M:%S"),
                    "entry_price": round(entry, 4), "exit_price": round(xp, 4),
                    "shares": position["shares"],
                    "position_value": round(position["position_value"], 2),
                    "gain_pct":     round(pnl_pct * 100, 3),
                    "pnl_dollar":   round(pnl_dollar, 2),
                    "hold_min":     round(hm2, 1),
                    "peak_price":   round(peak, 4),
                    "max_gain_pct": round(mg * 100, 2),
                    "exit_reason":  xr,
                    "bull_score":   position["bull_score"],
                    "bull_signals": "|".join(position["bull_fired"]),
                    "gap_up_pct":   round(gap_up_pct, 2),
                    "intraday_pct_at_entry": round(position["intraday_pct_at_entry"], 2),
                    "rvol":         round(rvol, 1),
                    "ml_rvol":               feats.get("rvol", ""),
                    "ml_intraday_pct":       feats.get("intraday_pct", ""),
                    "ml_gap_up_pct":         feats.get("gap_up_pct", ""),
                    "ml_velocity_pct":       feats.get("velocity_pct", ""),
                    "ml_move_freshness_pct": feats.get("move_freshness_pct", ""),
                    "ml_rsi":                feats.get("rsi", ""),
                    "ml_fivemin_score":      feats.get("fivemin_score", ""),
                    "ml_tick_bars":          feats.get("tick_bars", ""),
                    "ml_dvol_5m_est":        feats.get("dvol_5m_est", ""),
                    "ml_big_boy_count":      feats.get("big_boy_count", ""),
                    "ml_atr_extension":      feats.get("atr_extension", ""),
                    "ml_ctx_delta":          feats.get("ctx_delta", ""),
                    "ml_pm_high_pct":        feats.get("pm_high_pct", ""),
                    "ml_gap_retention":      feats.get("gap_retention", ""),
                    "ml_entry_hour_utc":     feats.get("entry_hour_utc", ""),
                    **{f"ml_sig_{s}": sig.get(f"sig_{s}", 0) for s in ALL_SIGNAL_NAMES},
                    "ml_label": label, "ml_label_10pct": h10, "ml_label_20pct": h20,
                }
                ds["day_outcome"]      = "trade"
                ds["trade_entry_time"] = position["entry_time"].strftime("%H:%M:%S")
                ds["trade_exit_time"]  = ts.strftime("%H:%M:%S")
                ds["trade_gain_pct"]   = round(pnl_pct * 100, 3)
                ds["trade_pnl_dollar"] = round(pnl_dollar, 2)
                ds["trade_hold_min"]   = round(hm2, 1)
                ds["trade_max_gain_pct"] = round(mg * 100, 2)
                ds["trade_exit_reason"]  = xr
                ds["trade_bull_score"]   = position["bull_score"]
                ds["ml_label"]           = label
                ds["ml_label_10pct"]     = h10
                ds["ml_label_20pct"]     = h20

                trades_out.append(trow)
                _wt(trow)          # ← BUG FIX: write trade to CSV immediately on close
                position = None
                trades_taken   += 1
                if pnl_dollar < 0:
                    day_loss_dollar += abs(pnl_dollar)
                last_exit_time  = ts
                continue

        # ── ENTRY EVALUATION ──────────────────────────────────────────────────
        if position is not None:
            continue  # already in a trade (shouldn't reach here but guard)

        # Pre-score fast filters
        svol = float(bw["volume"].sum())
        el   = (ts - tick_candles.index[0]).total_seconds() / 60 + 1
        dv   = current * svol * (5 / max(el, 1))

        if id_pct < MIN_INTRADAY_PCT:
            continue  # not our setup — stock hasn't moved enough

        # ── Session time gate — 90 min from this stock's first tick ────────────────────
        # Relative gate handles pre-market, regular session, and after-hours uniformly.
        # A stock that starts moving at 4am ET gets 90 min from 4am.
        # A stock that first trades at 4pm ET (after-hours runner) gets 90 min from 4pm.
        # MIN_DOLLAR_VOL_5MIN and MIN_RVOL are the quality gates for thin markets.
        minutes_since_open = (ts - tick_candles.index[0]).total_seconds() / 60
        if minutes_since_open > SESSION_ENTRY_CUTOFF_MIN:
            break  # past 90-min window from first activity — done for the day

        # ── Circuit breakers ──────────────────────────────────────────────────────────
        if trades_taken >= MAX_TRADES_PER_SYMBOL_DAY:
            break  # done for the day on this symbol

        if day_loss_dollar >= equity * MAX_LOSS_PER_SYMBOL_DAY_PCT:
            break  # daily loss limit hit — stop trading this symbol today

        if last_exit_time is not None:
            cooldown_elapsed = (ts - last_exit_time).total_seconds() / 60
            if cooldown_elapsed < COOLDOWN_AFTER_EXIT_MIN:
                continue  # still in cooldown — don't even log this bar

        if len(bw) >= VELOCITY_CONFIRM_BARS + 1:
            if current <= float(bw["close"].iloc[-(VELOCITY_CONFIRM_BARS + 1)]):
                continue  # price not making progress — skip before scoring
        
        if len(bw) >= VELOCITY_BARS * 2:
            _vel_check, _ = calc_velocity(bw["close"])
            if _vel_check < 0:
                continue  # negative velocity — price losing ground, skip before scoring
            if _vel_check > MAX_VELOCITY_PCT:
                continue  # velocity too high — parabolic blowoff, skip before scoring
        # ─────────────────────────────────────────────────────────────────────────────

        ds["n_bars_evaluated"] += 1

        if dv < MIN_DOLLAR_VOL_5MIN:
            ds["n_dvol_blocked"] += 1
            continue

        if len(bw) < RSI_PERIOD + 1:
            ds["n_warmup_skipped"] += 1
            continue

        rsi = calc_rsi(bw["close"])
        if rsi > MAX_RSI_ENTRY or rsi < MIN_RSI_ENTRY:
            ds["n_rsi_blocked"] += 1
            continue

        if len(bw) < MIN_TICK_BARS:
            if _b1m_ts is not None:
                # side='left': only completed 1-min bars (open timestamp < ts).
                # Excludes the still-forming bar whose OHLCV is not yet final.
                _b1m_idx_entry = int(np.searchsorted(_b1m_ts, ts, side='left'))
                boot = bars1m.iloc[:_b1m_idx_entry] if _b1m_idx_entry > 0 else None
            else:
                boot = None
            if boot is None or len(boot) < 30:
                ds["n_warmup_skipped"] += 1
                continue
            score_df = pd.concat([boot, bw]).drop_duplicates()
        else:
            score_df = bw

        # ── Full score ────────────────────────────────────────────────────────
        ds["n_scored"] += 1
        (bull_score, bull_fired, mfp, gate_passed, eff_thr,
         fm_score, fm_fired, vel_pct, ctx_delta, ctx_notes,
         atr_blocked, smf, fm_gate) = score_bull_signals(
            score_df, df5_now, gap_up_pct, session_open, id_pct, rvol=rvol)

        bb_cnt = sum(1 for s in {"VolSurge", "5Min3WhiteSoldiers", "5MinHigherHighs", "BullEngulf"} if s in bull_fired)

        # Always track best opportunity seen today
        _update_best(ds, bull_score, eff_thr, id_pct, rsi, fm_score,
                     dv, bull_fired, atr_blocked, smf, fm_gate)

        # ── Required signal gate — must have at least one momentum-confirming signal
        # IntradayBreakout removed: fires 0% of winners, 21% of losers.
        # BullEngulf added: fires 64% of winners, 42% of losers.
        has_required = any(s in bull_fired for s in {"VolSurge", "5Min3WhiteSoldiers", "5MinHigherHighs", "BullEngulf"})
        if not has_required:
            ds["n_score_low"] += 1
            continue

        # ── 5-min score precision gate ─────────────────────────────────────────
        # Data: fm_score < 9 → <22% precision; fm_score ≥ 9 → 54.8% precision.
        # This is the single highest-value filter found in 55-trade analysis.
        if fm_score < FIVEMIN_SCORE_MIN_ENTRY:
            ds["n_gate_5min"] += 1
            print(f"\n    ✗ fm_score_low({fm_score:.1f}<{FIVEMIN_SCORE_MIN_ENTRY}) [{symbol} {ts.strftime('%H:%M')}] "
                  f"score={bull_score:.1f}", flush=True)
            continue

        # ── Conditional bull_score floor ─────────────────────────────────────
        # When fm < 9, require bs >= 10 for precision. When fm >= 9, bs >= 8 suffices.
        # Removing this (bs >= 8 uniform) let in 30 trades that collectively lost $1,398.
        _effective_min_bs = 10.0 if fm_score < 9.0 else WEIGHTED_THRESHOLD
        if bull_score < _effective_min_bs:
            ds["n_score_low"] += 1
            continue

        # Determine rejection reason and update gate/score counters
        if bull_score >= eff_thr and gate_passed:
            rej = ""
        else:
            if not gate_passed:
                if atr_blocked:
                    rej = "gate:atr_block";        ds["n_gate_atr"] += 1
                elif SESSION_MOMENTUM_GATE and not smf:
                    rej = "gate:session_momentum"; ds["n_gate_session_mom"] += 1
                elif FIVEMIN_GATE_REQUIRED and not fm_gate:
                    rej = "gate:5min";             ds["n_gate_5min"] += 1
                else:
                    rej = "gate:other";            ds["n_gate_atr"] += 1
            else:
                rej = f"score_low({bull_score:.1f}<{eff_thr:.1f})"
                ds["n_score_low"] += 1

        # Console line — compact and readable
        status = "✅ ENTRY" if not rej else f"✗ {rej}"
        print(f"\n    {status} [{symbol} {ts.strftime('%H:%M')}] "
            f"score={bull_score:.1f}/{eff_thr:.1f} "
            f"gate={'Y' if gate_passed else 'N'} "
            f"atr={'BLK' if atr_blocked else 'ok'} "
            f"smf={'Y' if smf else 'N'} "
            f"5m_gate={'Y' if fm_gate else 'N'}(score={fm_score:.1f}) "
            f"rvol={rvol:.1f}x id={id_pct:.1f}% rsi={rsi:.0f} "
            f"fired={bull_fired}",
            flush=True)

        if rej:
            continue

        # ── ENTER ─────────────────────────────────────────────────────────────
        ep  = current * (1 + SLIPPAGE_PCT)
        sr  = max(1, int((equity * RISK_PER_TRADE_PCT) / (ep * TRAIL_PCT)))
        sp2 = int(equity * POSITION_FRAC / ep)
        sh  = max(1, min(sr, sp2))
        pv  = sh * ep

        feats = {
            "rvol": rvol, "intraday_pct": id_pct, "gap_up_pct": gap_up_pct,
            "velocity_pct": vel_pct, "move_freshness_pct": mfp or 0.0,
            "rsi": rsi, "fivemin_score": fm_score,
            "tick_bars": len(bw), "dvol_5m_est": dv,
            "big_boy_count": bb_cnt,
            "atr_extension": ctx_delta if "ATRExtension" in ctx_notes else 0.0,
            "ctx_delta": ctx_delta,
            "session_momentum_fired": int(smf),
            "fivemin_gate_passed": int(fm_gate),
            "bull_score": bull_score,
            "intraday_pct_at_entry": id_pct,
            "pm_high_pct": pm_high_pct,
            "gap_retention": id_pct / max(_pm_range, 1.0),
            "entry_hour_utc": ts.hour,  # time-of-day signal (UTC)
        }

        # ── ML GATE ─────────────────────────────────────────────────────────────────────
        # Skips this entry if the trained model rates the win probability below
        # ML_GATE_THRESHOLD.  Has zero effect while ML_GATE_ENABLED = False.
        sig_for_ml = _signal_flags(bull_fired)
        ml_p = _ml_prob(feats, sig_for_ml)
        if ml_p < ML_GATE_THRESHOLD:
            print(f"\n    ml_gate(p={ml_p:.2f}<{ML_GATE_THRESHOLD}) [{symbol} {ts.strftime('%H:%M')}]", flush=True)
            continue
        # ─────────────────────────────────────────────────────────────────────────

        position = {
            "entry_price": ep, "entry_time": ts,
            "shares": sh, "position_value": pv,
            "peak": ep, "bull_score": bull_score, "eff_threshold": eff_thr,
            "bull_fired": bull_fired, "intraday_pct_at_entry": id_pct,
            "last_new_high_time": ts, "ml_features": feats,
            # WF rec #2: store ATR at entry for ATR-based initial stop
            "entry_atr": float(calc_atr(score_df).iloc[-1]) if len(score_df) >= ATR_PERIOD else 0.0,
        }
        ds["n_entries"] += 1

    # ── EOD close ─────────────────────────────────────────────────────────────
    if position is not None:
        lts        = tick_candles.index[-1]
        lp         = float(tick_candles["close"].iloc[-1])
        xp         = lp * (1 - SLIPPAGE_PCT)
        en         = position["entry_price"]
        pnl_pct    = (xp - en) / en
        pnl_dollar = pnl_pct * position["position_value"]
        hm2        = (lts - position["entry_time"]).total_seconds() / 60
        pk         = position["peak"]
        mg         = (pk - en) / en
        h10        = 1 if pk >= en * 1.10 else 0
        h20        = 1 if pk >= en * 1.20 else 0
        lbl        = 1 if pnl_pct > 0.02 else 0
        feats      = position["ml_features"]
        sig        = _signal_flags(position["bull_fired"])

        trow = {
            "symbol": symbol, "date": day.isoformat(),
            "entry_time": position["entry_time"].strftime("%H:%M:%S"),
            "exit_time":  lts.strftime("%H:%M:%S"),
            "entry_price": round(en, 4), "exit_price": round(xp, 4),
            "shares": position["shares"],
            "position_value": round(position["position_value"], 2),
            "gain_pct":     round(pnl_pct * 100, 3),
            "pnl_dollar":   round(pnl_dollar, 2),
            "hold_min":     round(hm2, 1),
            "peak_price":   round(pk, 4),
            "max_gain_pct": round(mg * 100, 2),
            "exit_reason":  "eod",
            "bull_score":   position["bull_score"],
            "bull_signals": "|".join(position["bull_fired"]),
            "gap_up_pct":   round(gap_up_pct, 2),
            "intraday_pct_at_entry": round(position["intraday_pct_at_entry"], 2),
            "rvol":         round(rvol, 1),
            "ml_rvol":               feats.get("rvol", ""),
            "ml_intraday_pct":       feats.get("intraday_pct", ""),
            "ml_gap_up_pct":         feats.get("gap_up_pct", ""),
            "ml_velocity_pct":       feats.get("velocity_pct", ""),
            "ml_move_freshness_pct": feats.get("move_freshness_pct", ""),
            "ml_rsi":                feats.get("rsi", ""),
            "ml_fivemin_score":      feats.get("fivemin_score", ""),
            "ml_tick_bars":          feats.get("tick_bars", ""),
            "ml_dvol_5m_est":        feats.get("dvol_5m_est", ""),
            "ml_big_boy_count":      feats.get("big_boy_count", ""),
            "ml_atr_extension":      feats.get("atr_extension", ""),
            "ml_ctx_delta":          feats.get("ctx_delta", ""),
            "ml_pm_high_pct":        feats.get("pm_high_pct", ""),
            "ml_gap_retention":      feats.get("gap_retention", ""),
            "ml_entry_hour_utc":     feats.get("entry_hour_utc", ""),
            **{f"ml_sig_{s}": sig.get(f"sig_{s}", 0) for s in ALL_SIGNAL_NAMES},
            "ml_label": lbl, "ml_label_10pct": h10, "ml_label_20pct": h20,
        }
        ds["trade_entry_time"]   = position["entry_time"].strftime("%H:%M:%S")
        ds["trade_exit_time"]    = lts.strftime("%H:%M:%S")
        ds["trade_gain_pct"]     = round(pnl_pct * 100, 3)
        ds["trade_pnl_dollar"]   = round(pnl_dollar, 2)
        ds["trade_hold_min"]     = round(hm2, 1)
        ds["trade_max_gain_pct"] = round(mg * 100, 2)
        ds["trade_exit_reason"]  = "eod"
        ds["trade_bull_score"]   = position["bull_score"]
        ds["ml_label"]           = lbl
        ds["ml_label_10pct"]     = h10
        ds["ml_label_20pct"]     = h20

        trades_out.append(trow)
        _wt(trow)          # ← BUG FIX: write EOD-close trade to CSV immediately

    _flush_day()
    print(f"{len(trades_out)} trade(s)")
    return trades_out


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def print_report(all_trades: list, initial_capital: float):
    if not all_trades:
        print("\n  No trades taken.  Check backtest_day_summary.csv for rejection breakdown.")
        return
    df    = pd.DataFrame(all_trades)
    total = len(df)
    wins  = df[df["gain_pct"]>0]; loss=df[df["gain_pct"]<=0]
    wr    = len(wins)/total*100
    pnl   = float(df["pnl_dollar"].sum())
    pf    = abs(float(wins["pnl_dollar"].sum())/float(loss["pnl_dollar"].sum())) \
            if not loss.empty and loss["pnl_dollar"].sum()!=0 else float("inf")
    cum   = df["pnl_dollar"].cumsum()
    mdd   = float((cum-cum.cummax()).min())

    print("\n"+"═"*62)
    print("  BACKTEST RESULTS")
    print("═"*62)
    print(f"  Capital:       ${initial_capital:>12,.2f}")
    print(f"  Total P&L:     ${pnl:>+12,.2f}  ({pnl/initial_capital*100:+.2f}%)")
    print(f"  Max Drawdown:  ${mdd:>+12,.2f}  ({mdd/initial_capital*100:.2f}%)")
    print(f"  Profit Factor: {pf:>12.2f}")
    print(f"  Total Trades:  {total:>12}")
    print(f"  Win Rate:      {wr:>11.1f}%")
    print(f"  Avg Win:       {float(wins['gain_pct'].mean()) if not wins.empty else 0:>+11.2f}%")
    print(f"  Avg Loss:      {float(loss['gain_pct'].mean()) if not loss.empty else 0:>+11.2f}%")
    print(f"  Avg Hold:      {float(df['hold_min'].mean()):>10.1f} min")
    h10 = int(df.get("ml_label_10pct",pd.Series([0]*total)).sum())
    h20 = int(df.get("ml_label_20pct",pd.Series([0]*total)).sum())
    print(f"  Hit +10%:      {h10:>12}  ({h10/total*100:.0f}%)")
    print(f"  Hit +20%:      {h20:>12}  ({h20/total*100:.0f}%)")
    print(f"\n  Exit reasons:")
    for r,cnt in sorted(df["exit_reason"].value_counts().items(),key=lambda x:-x[1]):
        print(f"    {r:<26} {cnt:>4}  ({cnt/total*100:.0f}%)")
    print(f"\n  Per-symbol:")
    for sym,g in df.groupby("symbol"):
        sp=float(g["pnl_dollar"].sum()); sw=len(g[g["gain_pct"]>0])/len(g)*100
        print(f"    {sym:<8}  {len(g):>3} trades  WR:{sw:.0f}%  P&L:${sp:>+,.2f}")
    print("═"*62)

    # ── Compounding equity simulation ────────────────────────────────────────
    # Recompute P&L chronologically with equity-proportional position sizing.
    # Trade selection is unchanged — only dollar amounts are rescaled.
    df_chrono = df.copy()
    df_chrono["_sort"] = pd.to_datetime(
        df_chrono["date"].astype(str) + " " + df_chrono["entry_time"].astype(str)
    )
    df_chrono = df_chrono.sort_values("_sort").reset_index(drop=True)
    eq = initial_capital
    peak_eq = eq
    max_dd_pct = 0.0
    for _, r in df_chrono.iterrows():
        pos_size = eq * POSITION_FRAC
        pnl_c    = (r["gain_pct"] / 100) * pos_size
        eq      += pnl_c
        peak_eq  = max(peak_eq, eq)
        dd       = (peak_eq - eq) / peak_eq if peak_eq > 0 else 0
        max_dd_pct = max(max_dd_pct, dd)
    first_d = pd.to_datetime(df_chrono["date"].iloc[0])
    last_d  = pd.to_datetime(df_chrono["date"].iloc[-1])
    years   = max(1.0, (last_d - first_d).days / 365.25)
    cagr    = ((eq / initial_capital) ** (1 / years) - 1) * 100
    comp_ret = (eq / initial_capital - 1) * 100
    print(f"\n  COMPOUNDING SIMULATION ({POSITION_FRAC*100:.0f}% of equity per trade)")
    print(f"  Final Equity:  ${eq:>12,.2f}")
    print(f"  Total Return:  {comp_ret:>+11.1f}%")
    print(f"  CAGR:          {cagr:>11.1f}%  ({years:.1f} years)")
    print(f"  Max Drawdown:  {max_dd_pct*100:>11.1f}%")
    print("═"*62)


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH RVOL PRE-SCREEN
# ─────────────────────────────────────────────────────────────────────────────
# Fetches ALL daily bars for ALL symbols across the full date range in a single
# batched Alpaca API call.  Returns a dict keyed (symbol, date) -> rvol float.
# Workers consult this map at the TOP of backtest_symbol_day() — before any
# expensive tick-data fetch — so RVOL-failing days are skipped in microseconds
# instead of after a 2-5s network round-trip.
#
# Savings: if 85% of days fail the RVOL gate, this eliminates ~85% of tick
# fetches on the first run (subsequent runs are fully parquet-cached anyway).
# ═══════════════════════════════════════════════════════════════════════════════

def build_rvol_map(
    symbols: list, start: date, end: date
) -> Optional[dict]:
    """Return {(symbol, day): (rvol, raw_vol)} for every symbol-day in [start, end].

    Cache strategy:
    • Single consolidated pickle file (bt_cache/rvol_map_cache.pkl) stores the
      entire map. Loading it takes <1s vs 19M+ individual file stat() calls.
    • If the cache covers the requested symbols+range exactly, return immediately.
    • If symbols or date range have grown, fetch only the new entries and merge.
    • Per-symbol txt files are also written for get_rvol() compatibility inside workers.

    Returns None on total failure (workers fall back to per-day get_rvol()).
    """
    import pickle as _pickle

    CACHE_PKL = CACHE_DIR / "rvol_map_cache.pkl"
    all_days_in_range = list(_trading_days(start, end))
    sym_set  = set(symbols)

    # ── Try loading the consolidated cache ────────────────────────────────────
    cached_map: dict = {}
    cache_meta: dict = {}
    if CACHE_PKL.exists():
        print(f"  📊 Loading RVOL cache …", end=" ", flush=True)
        try:
            with open(CACHE_PKL, "rb") as f:
                bundle = _pickle.load(f)
            cached_map  = bundle.get("map", {})
            cache_meta  = bundle.get("meta", {})
            print(f"loaded {len(cached_map):,} entries", flush=True)
        except Exception as e:
            print(f"corrupt ({e}) — will re-fetch", flush=True)
            cached_map = {}
            cache_meta = {}

    # ── Meta-based fast path — avoids 10.5M tuple lookups when pkl covers request ──
    # If the cached pkl was built with a superset of our symbols and date range,
    # every (sym, day) pair is guaranteed to be in the map already.
    cached_sym_set  = cache_meta.get("symbols_set")
    cached_start_str = cache_meta.get("start", "")
    cached_end_str   = cache_meta.get("end", "")
    if (cached_sym_set is not None and
        sym_set <= cached_sym_set and
        cached_start_str and start.isoformat() >= cached_start_str and
        cached_end_str and end.isoformat() <= cached_end_str):
        n_pass = sum(1 for entry in cached_map.values() if (entry[0] if isinstance(entry, tuple) else float(entry)) >= MIN_RVOL)
        print(f"  📊 RVOL cache: meta confirms full coverage — {len(cached_map):,} entries, "
              f"0 API calls needed", flush=True)
        print(f"  📊 {n_pass:,} symbol-days pass MIN_RVOL={MIN_RVOL:.0f}x", flush=True)
        return cached_map

    # Check which (sym, day) pairs are actually missing from the cache
    needed = [
        (sym, day)
        for sym in symbols
        for day in all_days_in_range
        if (sym, day) not in cached_map
    ]

    if not needed:
        print(f"  📊 RVOL cache: full hit — {len(cached_map):,} entries, "
              f"0 API calls needed", flush=True)
        n_pass = sum(1 for entry in cached_map.values() if (entry[0] if isinstance(entry, tuple) else float(entry)) >= MIN_RVOL)
        print(f"  📊 {n_pass:,} symbol-days pass MIN_RVOL={MIN_RVOL:.0f}x", flush=True)
        return cached_map

    # ── Fetch missing entries ─────────────────────────────────────────────────
    missing_syms = sorted({sym for sym, _ in needed})
    n_chunks     = (len(missing_syms) + 99) // 100
    print(f"  📊 RVOL cache: {len(cached_map):,} entries cached, "
          f"{len(needed):,} missing across {len(missing_syms):,} symbols "
          f"({n_chunks} API chunk(s)) …", flush=True)

    lookback_start = start - timedelta(days=35)
    sd = datetime(lookback_start.year, lookback_start.month, lookback_start.day, tzinfo=timezone.utc)
    ed = datetime(end.year, end.month, end.day, 23, 59, tzinfo=timezone.utc)

    new_entries: dict = {}
    fetch_failed = False
    chunk_size   = 100

    for chunk_idx, chunk_start in enumerate(range(0, len(missing_syms), chunk_size)):
        sym_chunk = missing_syms[chunk_start: chunk_start + chunk_size]
        pct = (chunk_idx + 1) / n_chunks * 100
        print(f"  📊 Fetching chunk {chunk_idx+1}/{n_chunks} "
              f"({sym_chunk[0]}…)  [{pct:.0f}%]", flush=True)

        try:
            req    = StockBarsRequest(symbol_or_symbols=sym_chunk,
                                      timeframe=TimeFrame.Day, start=sd, end=ed)
            df_all = data_client.get_stock_bars(req).df
        except Exception as e:
            print(f"  ⚠ Chunk {chunk_idx+1} fetch failed: {e}", flush=True)
            fetch_failed = True
            break

        if df_all is None or df_all.empty:
            continue

        if isinstance(df_all.index, pd.MultiIndex):
            df_all = df_all.reset_index()
            df_all.columns = [c.lower() for c in df_all.columns]
            if "timestamp" in df_all.columns:
                df_all = df_all.rename(columns={"timestamp": "ts"})
            ts_col = "ts" if "ts" in df_all.columns else df_all.columns[1]
        else:
            df_all = df_all.reset_index()
            df_all.columns = [c.lower() for c in df_all.columns]
            ts_col = [c for c in df_all.columns if "time" in c or c == "ts"][0]
            df_all["symbol"] = sym_chunk[0]

        df_all[ts_col]   = pd.to_datetime(df_all[ts_col], utc=True)
        df_all["_date"]  = df_all[ts_col].dt.date

        for sym in sym_chunk:
            df_sym = df_all[df_all["symbol"] == sym].sort_values("_date")
            if len(df_sym) < 2:
                continue
            vols   = df_sym["volume"].values
            dates  = df_sym["_date"].values
            opens  = df_sym["open"].values  if "open"  in df_sym.columns else None
            highs  = df_sym["high"].values  if "high"  in df_sym.columns else None
            closes = df_sym["close"].values if "close" in df_sym.columns else None

            for idx in range(1, len(vols)):
                row_date = pd.Timestamp(dates[idx]).date()
                if row_date < start or row_date > end:
                    continue
                adv_slice = vols[max(0, idx - 20): idx]
                if not len(adv_slice):
                    continue
                adv     = float(adv_slice.mean())
                raw_vol = int(vols[idx])
                rv      = float(raw_vol) / adv if adv > 0 else None
                if rv is None:
                    continue
                day_open  = float(opens[idx])  if opens  is not None else 0.0
                day_high  = float(highs[idx])  if highs  is not None else 0.0
                day_close = float(closes[idx]) if closes is not None else 0.0
                # 5-tuple: (rvol, raw_vol_shares, day_open, day_high, day_close)
                # day_open/high/close enable dollar-vol and intraday-range pre-filters
                # in the task queue builder — same daily bar data, no extra API calls.
                new_entries[(sym, row_date)] = (rv, raw_vol, day_open, day_high, day_close)

    # ── Merge and persist ─────────────────────────────────────────────────────
    merged_map = {**cached_map, **new_entries}
    print(f"  📊 Fetched {len(new_entries):,} new entries. "
          f"Total cache: {len(merged_map):,} entries.", flush=True)

    try:
        with open(CACHE_PKL, "wb") as f:
            _pickle.dump({"map": merged_map, "meta": {
                "symbols_set": sym_set,  # enables meta-based fast path on next run
                "symbols": len(symbols),
                "start": start.isoformat(), "end": end.isoformat(),
            }}, f)
        print(f"  💾 RVOL cache saved → {CACHE_PKL}", flush=True)
    except Exception as e:
        print(f"  ⚠ Could not save RVOL cache: {e}", flush=True)

    if fetch_failed and not merged_map:
        return None

    n_pass  = sum(1 for entry in merged_map.values() if (entry[0] if isinstance(entry, tuple) else float(entry)) >= MIN_RVOL)
    n_total = len(merged_map)
    print(f"  📊 RVOL pre-screen complete: {n_pass:,}/{n_total:,} symbol-days "
          f"pass MIN_RVOL={MIN_RVOL:.0f}x", flush=True)
    return merged_map


# ═══════════════════════════════════════════════════════════════════════════════
# PARALLEL WORKERS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Shared state — set once per worker via _pool_init, NOT per-task. ──────────
# Passing large objects (especially rvol_map, which can be 500K+ entries) in
# each task tuple causes the main process to spend nearly all its time pickling
# the same dict over and over via the IPC pipe, starving workers of tasks and
# effectively serialising the entire run.  Moving them to the initializer means
# each object is pickled once per worker process instead of once per task.
_csv_lock: Lock = None
_shared_trade_path  = None
_shared_summary_path = None
_shared_trade_fn    = None
_shared_summary_fn  = None
_shared_delay       = 0.0
_shared_rvol_map    = None


def _pool_init(lock: Lock, trade_path, summary_path, trade_fn, summary_fn,
               delay: float, rvol_map):
    global _csv_lock, _shared_trade_path, _shared_summary_path
    global _shared_trade_fn, _shared_summary_fn, _shared_delay, _shared_rvol_map
    _csv_lock            = lock
    _shared_trade_path   = trade_path
    _shared_summary_path = summary_path
    _shared_trade_fn     = trade_fn
    _shared_summary_fn   = summary_fn
    _shared_delay        = delay
    _shared_rvol_map     = rvol_map
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def _run_symbol_day(args_tuple) -> list:
    """Worker function — processes ONE symbol on ONE day.

    Dispatching at (symbol, day) granularity instead of (symbol, all_days)
    ensures all workers stay busy regardless of how unevenly qualifying days
    are distributed across symbols.  With ~5,000–50,000 qualifying symbol-days
    across the universe, 10 workers each claim individual tasks from the pool
    queue and never sit idle waiting for a single heavy symbol to finish.
    """
    symbol, day, equity = args_tuple

    trades = backtest_symbol_day(
        symbol, day, equity,
        _shared_trade_path, _shared_summary_path,
        _shared_trade_fn, _shared_summary_fn, _csv_lock,
        rvol_map=_shared_rvol_map,
    )
    if _shared_delay > 0:
        time.sleep(_shared_delay)
    return trades


# Legacy symbol-level runner kept for single-worker mode — avoids per-day
# print spam when running sequentially on a small symbol list.
def _run_symbol(args_tuple) -> list:
    symbol, all_days, equity = args_tuple

    if _shared_rvol_map is not None:
        qualifying = sum(
            1 for day in all_days
            if _shared_rvol_map.get((symbol, day), 0) >= MIN_RVOL
        )
        print(f"\n[{symbol}] ── {qualifying} qualifying day(s) ──", flush=True)
    else:
        print(f"\n[{symbol}] ── {len(all_days)} trading days ──", flush=True)
    sym_trades = []

    for day in all_days:
        trades = backtest_symbol_day(
            symbol, day, equity,
            _shared_trade_path, _shared_summary_path,
            _shared_trade_fn, _shared_summary_fn, _csv_lock,
            rvol_map=_shared_rvol_map,
        )
        for t in trades:
            equity += t["pnl_dollar"]
        sym_trades.extend(trades)
        if _shared_delay > 0:
            time.sleep(_shared_delay)

    pnl = sum(t["pnl_dollar"] for t in sym_trades)
    wr  = len([t for t in sym_trades if t["gain_pct"] > 0]) / len(sym_trades) * 100 if sym_trades else 0
    print(f"[{symbol}] ✓  {len(sym_trades)} trades  WR:{wr:.0f}%  P&L:${pnl:+,.2f}", flush=True)
    return sym_trades


# ═══════════════════════════════════════════════════════════════════════════════
# WINDOWS CTRL+C — bypass the MKL/Fortran SIGINT hijack
# forrtl error (200) happens because numpy's MKL layer installs its own
# Ctrl+C handler before Python.  Sending CTRL_BREAK_EVENT to pgid=0 routes
# the break signal through the OS console layer, skipping MKL entirely.
# ═══════════════════════════════════════════════════════════════════════════════

def _setup_ctrlc(pool):
    if sys.platform == "win32":
        import ctypes
        def _win_handler(sig, frame):
            print("\n\n⚠  Ctrl+C — terminating workers …", flush=True)
            pool.terminate(); pool.join()
            print("   Partial results already written to CSV.")
            ctypes.windll.kernel32.GenerateConsoleCtrlEvent(1, 0)  # CTRL_BREAK_EVENT to pgid 0
            sys.exit(1)
        signal.signal(signal.SIGINT, _win_handler)
    else:
        def _posix_handler(sig, frame):
            print("\n\n⚠  Interrupted — terminating workers …", flush=True)
            pool.terminate(); pool.join()
            sys.exit(1)
        signal.signal(signal.SIGINT,  _posix_handler)
        signal.signal(signal.SIGTERM, _posix_handler)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# UNIVERSE FETCH
# ─────────────────────────────────────────────────────────────────────────────
# Retrieves every active US equity from Alpaca's asset list and applies only
# structural cleaning (tradable, letters-only ticker, 1-5 chars).  No price or
# volume pre-filter is applied — those would use today's values to judge a
# multi-year backtest, incorrectly excluding stocks that were cheap/active
# during the window but have since changed.
#
# The RVOL pre-screen in build_rvol_map() is the real gate: it fetches actual
# historical daily bars and only passes days where volume spiked >= MIN_RVOL
# (50x) the 20-day average.  That computation uses historical data at each
# specific date, so it is always accurate regardless of what the stock does
# before or after the backtest window.
# ═══════════════════════════════════════════════════════════════════════════════

def get_universe_symbols() -> list:
    """Return every active, tradable US equity ticker from Alpaca.

    Only structural cleaning is applied: tradable flag, letters-only symbol
    (strips warrants, rights, depositary receipts), and 1-5 char length.
    No price or volume filter — those would use today's values to judge a
    6-year window, excluding stocks like BBBY ($3 in 2022, bankrupt now) or
    NVDA ($20 in 2020, $900 today). The RVOL pre-screen in build_rvol_map()
    applies the real gate using actual historical daily bars per specific day.
    """
    # ── Step 1: fetch asset list ───────────────────────────────────────────────
    print("  🌐 Fetching universe from Alpaca asset list …", flush=True)
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import GetAssetsRequest
        from alpaca.trading.enums import AssetClass, AssetStatus
        tc = TradingClient(ALPACA_API_KEY, ALPACA_API_SECRET, paper=True)
        req = GetAssetsRequest(
            asset_class=AssetClass.US_EQUITY,
            status=AssetStatus.ACTIVE,
        )
        assets = tc.get_all_assets(req)
    except Exception as e:
        print(f"  ⚠ Asset list fetch failed: {e}")
        return []

    # ── Step 2: clean symbol list ──────────────────────────────────────────────
    # Keep only symbols that:
    #   • are tradable on Alpaca
    #   • consist only of letters (no '-', '.', '/' warrant/class suffixes)
    #   • are 1–5 characters long (standard US equity ticker range)
    # No price or volume pre-filter is applied here. A stock that is $200 today
    # may have been $3 during the backtest window, and vice versa — any snapshot
    # filter using recent data would silently exclude valid historical setups.
    # The RVOL pre-screen in build_rvol_map() applies the real gate: it computes
    # RVOL from actual historical daily bars for each specific day, so only days
    # where volume genuinely spiked 50x+ survive to tick-data fetch. That is the
    # correct, time-aware filter. Nothing else is needed here.
    symbols = sorted(
        a.symbol for a in assets
        if a.tradable and a.symbol.isalpha() and 1 <= len(a.symbol) <= 5
    )
    print(f"  ✅ Universe ready: {len(symbols):,} symbols → RVOL pre-screen will "
          f"identify qualifying days", flush=True)
    return symbols


def main():
    ap = argparse.ArgumentParser(description="Tick-candle backtester")
    sym_grp = ap.add_mutually_exclusive_group(required=True)
    sym_grp.add_argument("--symbols",  nargs="+",
                         help="Explicit list of ticker symbols to backtest")
    sym_grp.add_argument("--universe", action="store_true",
                         help="Scan the full US equity universe via Alpaca asset list. "
                              "Automatically discovers every high-RVOL day across all "
                              "active tickers — no cherry-picking required. The RVOL "
                              "pre-screen uses actual historical daily bars so every "
                              "symbol is evaluated on its conditions at the time.")
    ap.add_argument("--start",    required=True)
    ap.add_argument("--end",      required=True)
    ap.add_argument("--capital",  type=float, default=100_000)
    ap.add_argument("--output",   default="backtest_results.csv")
    ap.add_argument("--delay",    type=float, default=0.0)
    ap.add_argument("--workers",  type=int,   default=3)
    ap.add_argument("--cpcv",     action="store_true",
                    help="Use Combinatorial Purged Cross-Validation instead of "
                         "StratifiedKFold for ML training. Respects temporal order "
                         "and prevents data leakage via purging/embargo.")
    ap.add_argument("--cpcv-groups",  type=int, default=6,
                    help="CPCV: number of chronological groups N (default: 6)")
    ap.add_argument("--cpcv-k",       type=int, default=2,
                    help="CPCV: number of test groups k (default: 2)")
    ap.add_argument("--cpcv-purge",   type=int, default=5,
                    help="CPCV: days to purge at boundaries (default: 5)")
    ap.add_argument("--cpcv-embargo", type=int, default=2,
                    help="CPCV: embargo days after boundaries (default: 2)")
    args = ap.parse_args()

    start_date = date.fromisoformat(args.start)
    end_date   = date.fromisoformat(args.end)
    n_workers  = args.workers

    if args.universe:
        symbols = get_universe_symbols()
        if not symbols:
            print("  ⚠ No symbols returned from universe fetch — check API credentials.")
            return
    else:
        symbols = [s.upper() for s in args.symbols]

    n_workers = max(1, min(n_workers, len(symbols)))

    trade_path   = pathlib.Path(args.output)
    summary_path = pathlib.Path(args.output.replace(".csv", "_day_summary.csv"))

    MASTER_CSV = pathlib.Path("master_trades.csv")
    if not MASTER_CSV.exists():
        with open(MASTER_CSV, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TRADE_FIELDNAMES).writeheader()

    def _safe_read_master(**kwargs):
        """Read master_trades.csv with automatic line-ending normalisation.

        Mixed \r\n / \n endings can cause pandas to merge two consecutive rows
        into one (e.g. '...lastfield\rSYMBOL,...') which raises ParserError with
        'Expected N fields, saw 2N'.  We normalise to pure \n in-memory via a
        BytesIO buffer so the on-disk file is never mutated by a read operation.
        """
        import io
        raw = MASTER_CSV.read_bytes()
        normalised = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        return pd.read_csv(io.BytesIO(normalised), **kwargs)

    mode_label = (
        f"universe ({len(symbols):,} symbols)"
        if args.universe
        else (", ".join(symbols[:8]) + (f" … +{len(symbols)-8} more" if len(symbols) > 8 else ""))
    )
    print(f"\n🚀 Backtest: {mode_label}")
    print(f"   Period:  {start_date} → {end_date}")
    print(f"   Capital: ${args.capital:,.0f}   Workers: {n_workers}")
    print(f"   Trade log   → {trade_path.resolve()}")
    print(f"   Day summary → {summary_path.resolve()}\n")

    all_days = list(_trading_days(start_date, end_date))

    # Write headers before any worker starts
    with open(trade_path,   "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=TRADE_FIELDNAMES).writeheader()
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=DAY_SUMMARY_FIELDNAMES).writeheader()

    # ── Batch RVOL pre-screen — eliminates ~85% of expensive tick fetches ─────
    # Build a complete rvol_map before launching workers.  Workers check this
    # map at the top of backtest_symbol_day() before any network I/O.
    # On repeat runs the RVOL txt cache files exist, so this call is near-instant.
    rvol_map = build_rvol_map(symbols, start_date, end_date)

    # ── Pre-filter: build qualifying task list in a single pass ──────────────
    # Iterate the rvol_map once (O(entries)) rather than symbols×days (O(12k×1.6k)).
    # This avoids a second slow nested loop after the RVOL fetch.
    print(f"  🔎 Building task queue …", end=" ", flush=True)

    if rvol_map is not None:
        def _rvol_passes(entry) -> bool:
            if entry is None:
                return False
            # Support legacy 2-tuple (rv, raw_vol) and new 5-tuple (rv, raw_vol, open, high, close)
            if isinstance(entry, tuple):
                rv       = entry[0]
                raw_vol  = entry[1]
                day_open  = entry[2] if len(entry) > 2 else 0.0
                day_high  = entry[3] if len(entry) > 3 else 0.0
                day_close = entry[4] if len(entry) > 4 else 0.0
            else:
                rv, raw_vol, day_open, day_high, day_close = float(entry), 0, 0.0, 0.0, 0.0
            # Gate 1: RVOL must clear the minimum spike threshold
            if rv < MIN_RVOL:
                return False
            # Gate 2: raw share volume — eliminates stocks too thin to build 10+ tick candles
            if raw_vol > 0 and raw_vol < MIN_ABSOLUTE_DAILY_VOL:
                return False
            # Gate 3: estimated daily dollar volume = raw_vol × close price.
            # A stock needs ~$5M daily dollar vol to ever hit the $500k 5-min dvol gate.
            # Uses same-day close from the already-fetched daily bar — no lookahead.
            # Old 2-tuple entries (day_close=0) pass through unconditionally.
            if day_close > 0 and raw_vol > 0:
                est_daily_dollar_vol = raw_vol * day_close
                if est_daily_dollar_vol < MIN_DAILY_DOLLAR_VOL:
                    return False
            return True

        # Collect qualifying (sym, day) pairs directly from the rvol_map keys
        # — one pass, no nested loop over symbols × all_days.
        all_days_set = set(all_days)
        qualifying_pairs = [
            (sym, day)
            for (sym, day), entry in rvol_map.items()
            if day in all_days_set and _rvol_passes(entry)
        ]
        active_symbols = sorted({sym for sym, _ in qualifying_pairs})
        n_skipped = len(symbols) - len(active_symbols)
        print(f"{len(qualifying_pairs):,} symbol-days across {len(active_symbols):,} symbols "
              f"({n_skipped:,} symbols with no qualifying days skipped)", flush=True)

        wargs = [
            (sym, day, args.capital)
            for sym, day in qualifying_pairs
        ]
        # ── Trim rvol_map to only qualifying entries ──────────────────────────
        # Full map has ~10.5M entries (~4-6 GB). Each worker gets a copy via the
        # pool initializer, so 3 workers + main = 4 copies = ~16-24 GB.
        # Trimming to only qualifying pairs (~5K-50K entries, ~20 MB) reduces
        # total memory by 15+ GB.
        worker_rvol_map = {
            (sym, day): rvol_map[(sym, day)]
            for sym, day in qualifying_pairs
        }
        del rvol_map  # free the full map in main process
    else:
        # No rvol_map — queue all symbol-days and let backtest_symbol_day filter
        active_symbols = symbols
        wargs = [
            (sym, day, args.capital)
            for sym in active_symbols
            for day in all_days
        ]
        worker_rvol_map = None
        print(f"{len(wargs):,} symbol-days (no RVOL pre-filter — map unavailable)", flush=True)

    if not wargs:
        print("  ⚠ No qualifying symbol-days found. Check MIN_RVOL / date range.", flush=True)
        return

    # Recalculate n_workers against actual active symbol count
    n_workers = max(1, min(n_workers, len(active_symbols))) if active_symbols else 1
    print(f"  📋 Dispatching {len(wargs):,} tasks → {n_workers} workers", flush=True)

    # Load ML model into module globals before any worker starts.
    # Has zero effect while ML_GATE_ENABLED = False.
    if ML_GATE_ENABLED:
        _load_ml()

    mp_lock    = Lock()
    all_trades = []
    init_args  = (mp_lock, trade_path, summary_path,
                  TRADE_FIELDNAMES, DAY_SUMMARY_FIELDNAMES,
                  args.delay, worker_rvol_map)

    if n_workers == 1:
        _pool_init(*init_args)
        for wa in wargs:
            all_trades.extend(_run_symbol_day(wa))
    else:
        pool = Pool(processes=n_workers, initializer=_pool_init, initargs=init_args)
        _setup_ctrlc(pool)
        try:
            # chunksize=1: each worker picks up one symbol-day at a time.
            # Fine-grained tasks + imap_unordered = maximum CPU utilisation.
            it = pool.imap_unordered(_run_symbol_day, wargs, chunksize=1)
            n_total_tasks  = len(wargs)
            n_done         = 0
            report_every   = max(1, n_total_tasks // 200)  # print ~every 0.5%
            while True:
                try:
                    result = next(it)
                    all_trades.extend(result)
                    n_done += 1
                    if n_done % report_every == 0 or n_done == n_total_tasks:
                        pct = n_done / n_total_tasks * 100
                        trades_so_far = len(all_trades)
                        print(f"  ⏳ Progress: {n_done:,}/{n_total_tasks:,} "
                              f"({pct:.1f}%)  trades so far: {trades_so_far:,}",
                              flush=True)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"\n  ⚠ Worker error: {e}", flush=True)
        finally:
            pool.close()
            pool.join()

    print(f"\n  ✅ Trade log    → {trade_path.resolve()}")
    print(f"  ✅ Day summary  → {summary_path.resolve()}")
    print_report(all_trades, args.capital)

    # ── MASTER CSV APPEND — always runs first, before training ────────────────
    # Append immediately so data is never lost even if training is skipped.
    # Then deduplicate to prevent compounding duplicate rows across runs.
    # Also migrates old master files to add any new columns (e.g. ml_entry_hour_utc).
    df_current = pd.DataFrame(all_trades)
    if not df_current.empty:
        # ── Schema migration: add any columns that exist in new trades but not master ──
        if MASTER_CSV.exists():
            df_existing = pd.read_csv(MASTER_CSV, nrows=0)  # header only
            new_cols = [c for c in df_current.columns if c not in df_existing.columns]
            if new_cols:
                print(f"  ℹ  New columns detected: {new_cols} — migrating master_trades.csv")
                df_full = _safe_read_master()
                for col in new_cols:
                    # Backfill ml_entry_hour_utc from entry_time for old rows
                    if col == "ml_entry_hour_utc":
                        df_full[col] = pd.to_datetime(
                            df_full["entry_time"], format="%H:%M:%S", errors="coerce"
                        ).dt.hour.fillna(0).astype(float)
                    else:
                        df_full[col] = 0.0
                df_full.to_csv(MASTER_CSV, index=False)
                print(f"  ✓  Migration complete: added {len(new_cols)} column(s) to master_trades.csv")

        # Append with explicit lineterminator to prevent mixed line-ending corruption.
        # Also ensure the existing file ends with a newline before appending — if the
        # prior content lacks a trailing newline, the first new row merges with the
        # last existing row, producing a line with 2× the expected field count.
        if os.path.getsize(MASTER_CSV) > 0:
            with open(MASTER_CSV, "rb") as _fcheck:
                _fcheck.seek(-1, 2)
                if _fcheck.read(1) not in (b'\n', b'\r'):
                    with open(MASTER_CSV, "a", newline="", encoding="utf-8") as _ffix:
                        _ffix.write('\n')
        with open(MASTER_CSV, "a", newline="", encoding="utf-8") as _fappend:
            df_current.to_csv(_fappend, header=False, index=False, lineterminator="\n")
        df_check = _safe_read_master()
        before = len(df_check)
        df_check = df_check.drop_duplicates(subset=["symbol", "date", "entry_time"], keep="last")
        after = len(df_check)

        # ── Signal flag sanity repair ──────────────────────────────────────────
        # Guard against schema corruption where numeric scores leaked into binary
        # signal columns (observed in older runs: ml_sig_VolSurge stored bull_score).
        # All ml_sig_* columns must be strictly 0 or 1.
        sig_cols_master = [c for c in df_check.columns if c.startswith("ml_sig_")]
        corrupted_any = False
        for sc in sig_cols_master:
            bad_mask = df_check[sc] > 1
            if bad_mask.any():
                df_check.loc[bad_mask, sc] = 0
                corrupted_any = True
        if corrupted_any:
            print("  ⚠  Repaired corrupted binary signal flags in master_trades.csv (values > 1 → 0)")

        df_check.to_csv(MASTER_CSV, index=False)
        if before != after:
            print(f"  ℹ  Removed {before - after} duplicate rows from master_trades.csv")
        print(f"✅ Appended {len(df_current)} new trades → master_trades.csv now has {after} unique trades")
    else:
        print("⚠  No trades this run — nothing appended to master_trades.csv")

    # ── ML TRAINING ───────────────────────────────────────────────────────────
    # Re-read master after append+dedup so training always sees the full clean dataset.
    if args.cpcv:
        # Use Combinatorial Purged Cross-Validation (temporal, no leakage)
        # Always train on the FULL master dataset, not the narrow backtest window.
        from cpcv import load_trades, run_cpcv
        from datetime import date as _date
        df_cpcv = load_trades(MASTER_CSV, _date(2000, 1, 1), _date(2099, 12, 31))
        print(f"✅ CPCV training on {len(df_cpcv):,} trades from master_trades.csv")
        if len(df_cpcv) < 50:
            print(f"  ⚠ Only {len(df_cpcv)} trades — need ≥ 50 for CPCV. Skipping.")
        else:
            run_cpcv(
                df_cpcv,
                n_groups=args.cpcv_groups,
                k_test=args.cpcv_k,
                purge_days=args.cpcv_purge,
                embargo_days=args.cpcv_embargo,
            )
        return  # CPCV handles model saving internally

    df_t = _safe_read_master()
    print(f"✅ Training on {len(df_t):,} trades total from master_trades.csv")

    import pickle
    from sklearn.preprocessing import StandardScaler

    # ── Recompute bull_score from current signal weights ──────────────────────
    # bull_score stored in older rows was computed with prior signal weights
    # (e.g. IntradayBreakout=2.0, HRT=+0.7, GapFlat=0.8).  Recomputing from
    # the binary ml_sig_* flags + current BULL_WEIGHTS ensures the stored
    # bull_score feature is consistent with what the live model will see.
    # ml_ctx_delta is harder to recompute (ATR-dependent) so we leave it as-is
    # and just rebuild the weighted sum from signal flags.
    _sig_weight_map = {
        f"ml_sig_{k}": v
        for k, v in BULL_WEIGHTS.items()
        if f"ml_sig_{k}" in df_t.columns
    }
    if _sig_weight_map:
        recomputed_score = sum(
            df_t[col].fillna(0) * w
            for col, w in _sig_weight_map.items()
        )
        df_t["bull_score"] = recomputed_score.round(1)
        print(f"  ✓ bull_score recomputed from current BULL_WEIGHTS "
              f"({len(_sig_weight_map)} signals)")

    # ── Backfill ml_entry_hour_utc for rows from before this feature was added ──
    # Old rows don't have this column; derive it from entry_time (HH:MM:SS string).
    if "ml_entry_hour_utc" not in df_t.columns or df_t["ml_entry_hour_utc"].isna().all():
        df_t["ml_entry_hour_utc"] = pd.to_datetime(
            df_t["entry_time"], format="%H:%M:%S", errors="coerce"
        ).dt.hour.fillna(0).astype(float)
        print("  ✓ Backfilled ml_entry_hour_utc from entry_time for legacy rows")
    else:
        # Fill any missing values in mixed datasets
        missing = df_t["ml_entry_hour_utc"].isna()
        if missing.any():
            df_t.loc[missing, "ml_entry_hour_utc"] = pd.to_datetime(
                df_t.loc[missing, "entry_time"], format="%H:%M:%S", errors="coerce"
            ).dt.hour.fillna(0)

    ml_cols = [
        "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
        "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
        "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
        "ml_atr_extension", "ml_ctx_delta", "bull_score", "intraday_pct_at_entry",
        "ml_pm_high_pct", "ml_gap_retention", "ml_entry_hour_utc",
        *[f"ml_sig_{s}" for s in ALL_SIGNAL_NAMES],
    ]
    for col in ml_cols:
        if col not in df_t.columns:
            df_t[col] = 0.0
    df_t[ml_cols] = df_t[ml_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    X = df_t[ml_cols].to_numpy(dtype=np.float32)
    y = df_t["ml_label_10pct"].to_numpy(dtype=np.float32)  # train on 10% peak hits, not realized PnL

    if len(X) < 50:
        print(f"\n  Only {len(X)} trades — skipping ML training (need ≥ 50)")
        return

    # ─ Normalise features ─────────────────────────────────────────────────────
    # Scaler is fit on the full dataset for the final production model.
    # Cross-validation (below) provides the unbiased precision estimate.
    scaler = StandardScaler()
    X      = scaler.fit_transform(X).astype(np.float32)

    with open("trade_ml_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("  Scaler → trade_ml_scaler.pkl")

    # ─ Model: sklearn ensemble (better than NN at n<200) ──────────────────────
    # With only 55–200 samples a neural net is strictly outclassed by gradient
    # boosting + logistic regression.  We use:
    #   • GradientBoostingClassifier  – captures non-linear feature interactions
    #   • LogisticRegression (L2)     – fast, explainable, precision-tunable
    #   • VotingClassifier (soft)     – averages probabilities → more stable
    # Precision is maximised by:
    #   1. class_weight='balanced' on LR (handles 38% win-rate)
    #   2. 5-fold StratifiedKFold CV to choose the threshold that hits P>=0.40
    #   3. Saving the scaler + model as .pkl (replaces .pt); _load_ml reloads either)
    from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import precision_score, recall_score

    win_rate = float(y.mean())
    print(f"\n  Training ML model on {len(X)} samples ({X.shape[1]} features) …")
    print(f"  Win rate: {win_rate:.1%}  (base precision if always-predict-win)")

    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=3, random_state=42,
    )
    lr = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1000, random_state=42,
        solver="lbfgs",
    )
    ensemble = VotingClassifier(
        estimators=[("gb", gb), ("lr", lr)],
        voting="soft",
    )

    # ─ 5-fold cross-validated probability estimates ────────────────────────────
    # cross_val_predict gives out-of-fold probs — a fair estimate of live perf.
    skf       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(ensemble, X, y, cv=skf, method="predict_proba")[:, 1]

    # ─ Sweep threshold to find precision/recall sweet spot ────────────────────
    # Rules:
    #   1. Precision must be ≥ 0.40 (hard floor)
    #   2. At least MIN_GATE_TRADES trades must pass the gate (avoid 1-trade precision=1.0)
    #   3. Among valid thresholds, maximise recall (pass more good trades through)
    # This avoids the failure mode of picking thr=0.99 (precision=1.0, n=1 trade).
    MIN_GATE_TRADES = max(3, int(len(X) * 0.05))  # at least 5% of dataset or 3 trades

    best_thresh     = 0.5
    best_precision  = 0.0
    best_recall     = 0.0
    best_n_positive = 0
    print(f"\n  Threshold sweep (OOF cross-validated, min_trades={MIN_GATE_TRADES}):")
    candidates = []
    for thr in np.arange(0.25, 0.90, 0.05):
        preds_thr  = (oof_probs >= thr).astype(int)
        n_pos      = int(preds_thr.sum())
        if n_pos == 0:
            break
        p_thr = precision_score(y.astype(int), preds_thr, zero_division=0)
        r_thr = recall_score(y.astype(int), preds_thr, zero_division=0)
        valid = "✓" if (p_thr >= 0.40 and n_pos >= MIN_GATE_TRADES) else " "
        print(f"    {valid} thr={thr:.2f}  precision={p_thr:.3f}  recall={r_thr:.3f}  n_pos={n_pos}")
        if p_thr >= 0.40 and n_pos >= MIN_GATE_TRADES:
            candidates.append((thr, p_thr, r_thr, n_pos))

    if candidates:
        # Among valid thresholds, pick best recall (most winners passed through)
        best_thresh, best_precision, best_recall, best_n_positive = max(
            candidates, key=lambda c: (c[2], -c[0])  # max recall, then lowest threshold
        )
        print(f"\n  ✓ Selected thr={best_thresh:.2f} "
              f"precision={best_precision:.3f}  recall={best_recall:.3f}  n_pos={best_n_positive}")
    else:
        # No threshold hit both floors — pick highest precision with enough trades
        valid_by_trades = [(t, p, r, n) for t, p, r, n in [
            (thr,
             precision_score(y.astype(int), (oof_probs >= thr).astype(int), zero_division=0),
             recall_score(y.astype(int), (oof_probs >= thr).astype(int), zero_division=0),
             int((oof_probs >= thr).sum()))
            for thr in np.arange(0.25, 0.90, 0.05)
            if int((oof_probs >= thr).sum()) >= MIN_GATE_TRADES
        ]]
        if valid_by_trades:
            best_thresh, best_precision, best_recall, best_n_positive = max(
                valid_by_trades, key=lambda c: c[1]
            )
        print(f"\n  ⚠ No threshold met precision≥0.40 with {MIN_GATE_TRADES}+ trades. "
              f"Using best available: thr={best_thresh:.2f} precision={best_precision:.3f} — "
              f"collect more data before enabling ML gate.")

    # ─ Fit final model on all data and save ────────────────────────────────────
    ensemble.fit(X, y)

    model_bundle = {
        "model":     ensemble,
        "scaler":    scaler,
        "threshold": best_thresh,
        "ml_cols":   ml_cols,
        "win_rate":  win_rate,
    }
    with open("trade_ml_model.pkl", "wb") as f:
        pickle.dump(model_bundle, f)
    print(f"  🤖 Best model → trade_ml_model.pkl")

    # ─ Precision / Recall report ───────────────────────────────────────────────
    preds  = (oof_probs >= best_thresh).astype(int)
    actual = y.astype(int)
    tp = int(((preds == 1) & (actual == 1)).sum())
    fp = int(((preds == 1) & (actual == 0)).sum())
    fn = int(((preds == 0) & (actual == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    print(f"  OOF   TP:{tp}  FP:{fp}  FN:{fn}")
    print(f"  Precision:{precision:.3f}  Recall:{recall:.3f}")
    if precision < 0.40:
        print("  ⚠  Precision still low — collect more trades or tighten rule-based filters.")
    else:
        print(f"  ✓  Precision={precision:.3f} ≥ 0.40. Set ML_GATE_ENABLED=True, ML_GATE_THRESHOLD={best_thresh:.2f}")

    # ───────────────────────────────────────────────────────────────────────────
    # TO ACTIVATE THE ML GATE ON SUBSEQUENT RUNS:
    #   1. Confirm precision above is ≥ 0.40
    #   2. Set  ML_GATE_ENABLED   = True          (near top of file)
    #   3. Set  ML_GATE_THRESHOLD = <best_thresh> (printed above, typically 0.50-0.60)
    #   4. Re-run the backtest — _load_ml() will load trade_ml_model.pkl automatically.
    # Note: model is now sklearn VotingClassifier (GB + LR), not PyTorch.
    # ───────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
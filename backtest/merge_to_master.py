#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

MASTER = Path("master_trades.csv")
OLD_FILES = [
    "backtest_results.csv",
]

# Required columns in final master
REQUIRED_COLS = [
    "symbol", "date", "entry_time", "exit_time", "entry_price", "exit_price",
    "shares", "position_value", "gain_pct", "pnl_dollar", "hold_min",
    "peak_price", "max_gain_pct", "exit_reason", "bull_score", "bull_signals",
    "gap_up_pct", "intraday_pct_at_entry", "rvol",
    "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
    "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
    "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
    "ml_atr_extension", "ml_ctx_delta",
    "ml_label", "ml_label_10pct", "ml_label_20pct",
]

# Add all signal columns dynamically
ALL_SIGNAL_NAMES = [  # copy from your backtest
    "VolSurge", "IntradayBreakout", "VWAPReclaim", "GapUp", "Velocity",
    "EMA9Bullish", "BullEngulf", "BollingerBreak", "TickMomentumConsistency",
    "5MinTrend", "5MinVWAPHold", "5MinHigherHighs", "5MinVolBuild",
    "5Min3WhiteSoldiers", "5MinRSIBullish",
    "SessionMomentum", "HourlyRVOLTrend", "HTFAlignment",
    "MoveFreshness", "HigherHighsNoVWAP",
]
for s in ALL_SIGNAL_NAMES:
    REQUIRED_COLS.append(f"ml_sig_{s}")

# Create master with header if it doesn't exist
if not MASTER.exists():
    pd.DataFrame(columns=REQUIRED_COLS).to_csv(MASTER, index=False)
    print("Created empty master_trades.csv")

# Merge everything
all_dfs = []
for f in OLD_FILES:
    p = Path(f)
    if p.exists():
        df = pd.read_csv(p)
        # Add missing columns with safe defaults
        for col in REQUIRED_COLS:
            if col not in df.columns:
                if col.startswith("ml_sig_"):
                    df[col] = 0
                elif col in ["bull_score", "intraday_pct_at_entry"]:
                    df[col] = 0.0
                else:
                    df[col] = None
        # Keep only the columns we want (in correct order)
        df = df[REQUIRED_COLS]
        all_dfs.append(df)
        print(f"Added {len(df)} trades from {f}")

if all_dfs:
    combined = pd.concat(all_dfs, ignore_index=True)
    # Append to master (no header)
    combined.to_csv(MASTER, mode="a", header=False, index=False)
    print(f"\n✅ SUCCESS: master_trades.csv now has {len(combined):,} total trades")
else:
    print("No files found to merge")
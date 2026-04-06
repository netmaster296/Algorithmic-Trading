#!/usr/bin/env python3
# shitposttradebot_live.py
# ═══════════════════════════════════════════════════════════════════════════════
# Live / Paper trading bot for the Shitpost Trade Bot momentum strategy.
# Connects to Alpaca paper trading API for real-time execution.
#
# Architecture (ported from shitposttradebot_tickv3):
#   Stage 1: Snapshot scan of full US equity universe every ~60s
#            → filters by intraday%, gap%, price, dollar volume
#            → RVOL + RSI gate on top candidates
#   Stage 2: Watchlist monitoring every ~15s
#            → WebSocket tick candle building for subscribed symbols
#            → Full signal scoring + ML gate → entry
#   Exits:   Two-tier WS sell loop
#            Tier 1: fast in-memory stop check (no REST)
#            Tier 2: full bearish signal scoring + order submission
#
# Mirrors backtest_tickv6.py with all 6 walkforward recommendations:
#   1. fm_score gate lowered 9.0 → 7.5 (4× frequency)
#   2. ATR-based initial stop (let volatile stocks breathe)
#   3. ML gate stays disabled until 500+ trades
#   4. Conditional bull_score floor (≥10 unless fm_score≥9)
#   5. Runner RVOL threshold lowered 12 → 8
#   6. Removed Velocity/HTFAlignment/HigherHighsNoVWAP from scoring
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import time
import json
import csv
import random
import signal
import pickle
import logging
import pathlib
import argparse
import threading
from datetime import datetime, timezone, timedelta, date, time as dtime
from typing import Optional, Dict, List, Tuple

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

LOG_DIR = pathlib.Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"bot_{datetime.now().strftime('%Y%m%d')}.log", encoding="utf-8"),
        logging.StreamHandler(open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False)),
    ],
)
log = logging.getLogger("shitpostbot")


# ═══════════════════════════════════════════════════════════════════════════════
# ALPACA CLIENTS
# ═══════════════════════════════════════════════════════════════════════════════

ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET")
ALPACA_BASE_URL   = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

if not ALPACA_API_KEY or not ALPACA_API_SECRET:
    raise RuntimeError("Set ALPACA_API_KEY and ALPACA_API_SECRET in your .env file")

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest, GetOrdersRequest, GetAssetsRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus, AssetClass, AssetStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.live import StockDataStream
from alpaca.data.requests import (
    StockTradesRequest, StockBarsRequest, StockLatestTradeRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.stream import TradingStream

PAPER_TRADING = True

# Paper trading client
trading_client = TradingClient(ALPACA_API_KEY, ALPACA_API_SECRET, paper=PAPER_TRADING)
data_client    = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_API_SECRET)


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY PARAMETERS — kept in sync with backtest_tickv6.py
# All 6 walkforward recommendations applied.
# ═══════════════════════════════════════════════════════════════════════════════

TICK_CANDLE_SIZE    = 25
TICK_CANDLE_MAX_SEC = 30
MIN_TICK_CANDLE_VOL = 100
MIN_TICK_BARS       = 50

WEIGHTED_THRESHOLD            = 8.0
TIERED_THRESHOLD_INTRADAY_PCT = 15.0
TIERED_THRESHOLD_RAISED       = 11.0
MAX_RSI_ENTRY                 = 65.0
MIN_RSI_ENTRY                 = 55.0   # RSI 55-65 = best bucket. Below 55 = false starts.
MIN_INTRADAY_PCT              = 10.0
MIN_RVOL                      = 50.0
MIN_DOLLAR_VOL_5MIN           = 500_000
COOLDOWN_AFTER_EXIT_MIN       = 10.0
SESSION_ENTRY_CUTOFF_MIN      = 90.0
MAX_TRADES_PER_SYMBOL_DAY     = 1
MAX_LOSS_PER_SYMBOL_DAY_PCT   = 0.03
MIN_HOLD_BEFORE_SOFT_EXIT_MIN = 15.0

# WF rec #1: fm_score gate lowered from 9.0 → 7.5
FIVEMIN_SCORE_MIN_ENTRY       = 7.5

# WF rec #5: Runner RVOL threshold lowered from 12.0 → 8.0
RUNNER_RVOL_THRESHOLD         = 8.0

TRAIL_PCT          = 0.08
MIN_HOLD_BEFORE_TRAIL_MIN = 1.0  # no trailing stop for first 60 sec — only hard stop active.
BREAKEVEN_LOCK_PCT = 0.02   # lock hard floor at breakeven once peak >= 2%.
STAGE_1_GAIN_PCT   = 0.05
STAGE_1_TRAIL_PCT  = 0.07   # synced with backtest
STAGE_2_GAIN_PCT   = 0.10
STAGE_2_TRAIL_PCT  = 0.06
STAGE_3_GAIN_PCT   = 0.20
STAGE_3_TRAIL_PCT  = 0.10   # synced with backtest (was 0.12)
HARD_STOP_PCT      = 0.08   # synced with backtest (was 0.10)
MAX_LOSS_CAP_PCT   = 0.15   # emergency exit at -15% — gap-through protection
MAX_HOLD_MIN       = 240

BEARISH_WEIGHTED_THRESHOLD = 8.0
RISK_PER_TRADE_PCT = 0.05
POSITION_FRAC      = 0.15   # 15% of equity per trade — compounding amplifies returns
MAX_POSITIONS      = 2
SLIPPAGE_PCT       = 0.002

VELOCITY_BARS        = 15
MIN_VELOCITY_PCT     = 3.5
MAX_VELOCITY_PCT     = 2.0
VELOCITY_ACCEL_RATIO = 1.0
VELOCITY_CONFIRM_BARS = 3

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

RSI_PERIOD               = 14
ATR_PERIOD               = 14
ATR_EXTENSION_HARD_BLOCK = False
ATR_EXTENSION_PENALTY_THRESHOLD = 5.0
ATR_EXTENSION_PENALTY    = -0.8
SESSION_MOMENTUM_GATE    = False
SESSION_MOMENTUM_BONUS_THRESHOLD = 5.0

EXTREME_RVOL_THRESHOLD = 20.0
EXTREME_RVOL_HOLD_MIN  = 8.0

# WF rec #6: HTFAlignment removed from scoring
HTF_ALIGNMENT_BONUS    = 0.0

BLOWOFF_VOL_MULTIPLIER = 10.0
BLOWOFF_PENALTY        = -1.5
PEAK_VOL_STALE_MIN     = 120
PEAK_VOL_STALE_PENALTY = -0.5

HOURLY_RVOL_TREND_BONUS        = 0.0
HOURLY_RVOL_TREND_PENALTY_RVOL = 100.0
HOURLY_RVOL_TREND_PENALTY      = -0.5

VWAP_DEV_MIN_PCT = 0.003
MIN_1M_RVOL      = 3.0

# Signal names
ALL_SIGNAL_NAMES = [
    "VolSurge", "IntradayBreakout", "VWAPReclaim", "GapUp", "GapFlat", "Velocity",
    "EMA9Bullish", "BullEngulf", "BollingerBreak", "TickMomentumConsistency",
    "5MinTrend", "5MinVWAPHold", "5MinHigherHighs", "5MinVolBuild",
    "5Min3WhiteSoldiers", "5MinRSIBullish",
    "SessionMomentum", "HourlyRVOLTrend", "HTFAlignment",
    "MoveFreshness", "HigherHighsNoVWAP",
    "MACDBullish",
    "GapDownReversal",   # gap < -5% AND intraday > 10% = counter-trend momentum
    "MACDHistRising",    # MACD histogram positive and increasing = accelerating momentum
]

BULL_WEIGHTS = {
    "VolSurge":                1.5,   # reduced from 3.0: -10.4% delta over 263 master trades.
    "IntradayBreakout":       -1.0,
    "VWAPReclaim":             0.0,   # fires 0% of current trades — weight irrelevant. Neutral.
    "GapUp":                   0.0,   # insufficient sample (3 trades) to justify penalty or bonus.
    "GapFlat":                -0.5,
    "Velocity":                0.0,   # WF rec #6: removed
    "EMA9Bullish":            -0.5,
    "BullEngulf":              2.5,   # strongest predictive signal (+11.7% delta)
    "BollingerBreak":          1.5,
    "TickMomentumConsistency": 0.0,   # 0.9% fire rate — demoted
    "5MinTrend":               2.0,
    "5MinVWAPHold":            1.5,
    "5MinHigherHighs":         2.5,
    "5MinVolBuild":            1.5,
    "5Min3WhiteSoldiers":      2.5,
    "5MinRSIBullish":          0.0,   # -3.9% delta — demoted
    "SessionMomentum":        -1.5,
    "MACDBullish":             1.5,
    "GapDownReversal":         2.5,   # gap < -5% AND intraday > 10%. 75% WR in backtest.
    "MACDHistRising":          1.0,   # MACD histogram positive and increasing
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
# ML GATE (disabled until 500+ trades)
# ═══════════════════════════════════════════════════════════════════════════════

ML_GATE_ENABLED   = True
ML_GATE_THRESHOLD = 0.55    # thr=0.55 balances precision (73.6%) with trade count (174/445).
_ml_model  = None
_ml_scaler = None


_BACKTEST_DIR = pathlib.Path(__file__).resolve().parent / "backtest"


def _load_ml() -> bool:
    global _ml_model, _ml_scaler, ML_GATE_THRESHOLD
    pkl_path = _BACKTEST_DIR / "trade_ml_model.pkl"
    if not pkl_path.exists():
        log.warning(f"ML gate disabled -- no {pkl_path}")
        return False
    try:
        with open(pkl_path, "rb") as f:
            bundle = pickle.load(f)
        _ml_scaler = bundle["scaler"]
        _ml_model  = bundle["model"]
        ML_GATE_THRESHOLD = bundle.get("threshold", ML_GATE_THRESHOLD)
        log.info(f"ML gate loaded (threshold={ML_GATE_THRESHOLD:.2f})")
        return True
    except Exception as e:
        log.error(f"ML gate load failed: {e}")
        return False


def _ml_prob(feats: dict, signal_flags: dict) -> float:
    if not ML_GATE_ENABLED or _ml_model is None or _ml_scaler is None:
        return 1.0
    try:
        row = [
            feats.get("rvol", 0.0), feats.get("intraday_pct", 0.0),
            feats.get("gap_up_pct", 0.0), feats.get("velocity_pct", 0.0),
            feats.get("move_freshness_pct", 0.0), feats.get("rsi", 0.0),
            feats.get("fivemin_score", 0.0), feats.get("tick_bars", 0.0),
            feats.get("dvol_5m_est", 0.0), feats.get("big_boy_count", 0.0),
            feats.get("atr_extension", 0.0), feats.get("ctx_delta", 0.0),
            feats.get("bull_score", 0.0), feats.get("intraday_pct_at_entry", 0.0),
            feats.get("pm_high_pct", 0.0), feats.get("gap_retention", 0.0),
            feats.get("entry_hour_utc", 0.0),
            *[signal_flags.get(f"sig_{s}", 0) for s in ALL_SIGNAL_NAMES],
        ]
        x = np.array([row], dtype=np.float32)
        x = _ml_scaler.transform(x)
        prob = float(_ml_model.predict_proba(x)[0, 1])
        return prob
    except Exception:
        return 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# SCANNING / WEBSOCKET CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

SNAPSHOT_BATCH_SIZE   = 1000   # symbols per Alpaca snapshot API call
SCAN_INTERVAL_SEC     = 60     # ~1 min between full snapshot scans
WATCHLIST_CHECK_SEC   = 15     # check watchlist signals this often
WATCHLIST_TTL_MIN     = 60     # drop stale watchlist candidates
MIN_GAP_UP_PCT        = 15.0   # gap-up filter (set 0 to disable)
MIN_PRICE             = 1.0
MAX_PRICE             = 500.0

USE_WEBSOCKETS        = True
SELL_CHECK_INTERVAL_SEC = 5
CACHE_TTL_SEC         = 50     # REST bar cache (just under one bar)
FIVEMIN_CACHE_TTL_SEC = 280    # just under one 5-min bar
MAX_ROLLING_BARS      = 120    # max tick candles kept in live_bars_buffer
TICK_REST_BOOTSTRAP   = True   # seed bar history from REST until live ticks fill in

MAX_RETRIES           = 4
RETRY_BACKOFF_SEC     = 10


# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════════════════

exit_flag           = threading.Event()
emergency_sell_flag = threading.Event()

# Tick candle engine
live_bars_buffer: Dict[str, pd.DataFrame] = {}  # symbol → DataFrame of tick candles
tick_accum: Dict[str, list]  = {}
tick_candle_open: Dict[str, dict] = {}
_tick_lock = threading.Lock()

# Live price feed from WS
live_prices: Dict[str, float] = {}
ws_sell_check_event = threading.Event()

# WS subscription tracking
_ws_us_subscribed: Dict[str, set] = {"trades": set()}
_stock_stream:  Optional[StockDataStream]  = None
_trading_stream: Optional[TradingStream]   = None

# Caches
bars_cache: Dict[str, tuple]      = {}   # symbol → (DataFrame, fetch_time)
fivemin_bars_cache: Dict[str, tuple] = {}
_us_universe_cache: Dict[str, list] = {}

# Watchlist & positions
watchlist: Dict[str, dict] = {}
positions: Dict[str, "Position"] = {}
daily_trades: Dict[str, int]   = {}
daily_losses: Dict[str, float] = {}

# Sell cooldown
sell_cooldown: Dict[str, datetime] = {}
currently_selling: set = set()


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def with_retry(fn, label: str = ""):
    """Retry with exponential backoff."""
    delay = RETRY_BACKOFF_SEC
    for attempt in range(1, MAX_RETRIES + 1):
        if exit_flag.is_set():
            return None
        try:
            return fn()
        except Exception as e:
            if attempt == MAX_RETRIES:
                log.error(f"{label} gave up after {MAX_RETRIES} attempts: {e}")
                return None
            log.warning(f"{label} attempt {attempt}/{MAX_RETRIES} failed, retrying in {delay}s ({type(e).__name__})")
            interruptible_sleep(delay)
            delay *= 2
    return None


def interruptible_sleep(seconds: float):
    """Sleep that wakes early on exit/emergency flags."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if exit_flag.is_set() or emergency_sell_flag.is_set():
            return
        time.sleep(min(0.5, end - time.monotonic()))


def chunk_list(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]

def _session_volume_factor() -> float:
    """Projection factor to estimate full-day volume from current partial-day volume.

    The backtest computes RVOL using the FULL day's volume (it has all data).
    Live, we only have volume accumulated so far.  This factor projects partial
    volume to a full-day equivalent so the MIN_RVOL gate works in real-time.

    Returns 1.0 after market close (full volume already available).
    """
    now_utc = datetime.now(timezone.utc)
    now_min = now_utc.hour * 60 + now_utc.minute

    # Regular session: 13:30–20:00 UTC  (9:30 AM – 4:00 PM EDT)
    REG_OPEN  = 13 * 60 + 30   # 810
    REG_CLOSE = 20 * 60         # 1200
    PRE_OPEN  = 8 * 60          # 480  (4:00 AM EDT)
    SESSION   = 390             # regular-session minutes

    if now_min >= REG_CLOSE:
        return 1.0                          # post-close: full day available
    if now_min >= REG_OPEN:
        elapsed = max(5, now_min - REG_OPEN)  # floor 5 min to avoid wild proj.
        return SESSION / elapsed
    if now_min >= PRE_OPEN:
        # Pre-market volume is ~3-8% of daily.  Each PM minute produces
        # roughly 5% of what a regular-session minute produces.
        pm_elapsed = now_min - PRE_OPEN
        effective  = max(5, pm_elapsed * 0.05)
        return SESSION / effective
    return 1.0                              # before pre-market


def _session_elapsed_regular_min() -> float:
    """Estimated regular-session-equivalent minutes elapsed today.

    Used to time-adjust dollar-volume checks so the scanner doesn't
    under-estimate liquidity early in the session / pre-market.
    """
    now_utc = datetime.now(timezone.utc)
    now_min = now_utc.hour * 60 + now_utc.minute

    REG_OPEN  = 13 * 60 + 30
    REG_CLOSE = 20 * 60
    PRE_OPEN  = 8 * 60
    SESSION   = 390

    if now_min >= REG_CLOSE:
        return float(SESSION)
    if now_min >= REG_OPEN:
        return float(max(5, now_min - REG_OPEN))
    if now_min >= PRE_OPEN:
        return float(max(5, (now_min - PRE_OPEN) * 0.05))
    return float(SESSION)


def cleanup_old_websockets():
    """Force-close any lingering Alpaca WebSocket connections on startup."""
    global _stock_stream, _trading_stream

    log.info("Cleaning up any previous WebSocket connections...")

    # 1. Unsubscribe everything we know about
    if _stock_stream is not None:
        try:
            for feed in list(_ws_us_subscribed.keys()):
                subs = list(_ws_us_subscribed[feed])
                if subs:
                    if feed == "trades":
                        _stock_stream.unsubscribe_trades(*subs)
                    # Add other feeds if you ever use quotes/bars/etc.
                    log.info(f"Unsubscribed {len(subs)} symbols from {feed}")
            _ws_us_subscribed.clear()
        except Exception as e:
            log.warning(f"Error during unsubscribe: {e}")

    # 2. Stop both streams (this is the important part)
    for stream_name, stream_obj in [("stock", _stock_stream), ("trading", _trading_stream)]:
        if stream_obj is not None:
            try:
                stream_obj.stop()          # tells the stream to shut down
                log.info(f"Called .stop() on {stream_name} stream")
            except Exception as e:
                log.warning(f"Error stopping {stream_name} stream: {e}")

            # Extra aggressive: some users need to let the event loop breathe
            time.sleep(0.5)

    # 3. Null them out so we can recreate fresh ones
    _stock_stream = None
    _trading_stream = None

    # 4. Clear all local state that tracks subscriptions
    _ws_us_subscribed.clear()
    live_prices.clear()
    tick_accum.clear()
    tick_candle_open.clear()
    live_bars_buffer.clear()

    log.info("WebSocket cleanup completed.")


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATORS (same as backtest)
# ═══════════════════════════════════════════════════════════════════════════════

def calc_rsi(series: pd.Series, period: int = RSI_PERIOD) -> float:
    delta = series.diff()
    avg_g = delta.clip(lower=0).ewm(com=period-1, min_periods=period).mean()
    avg_l = (-delta).clip(lower=0).ewm(com=period-1, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0, float("nan"))
    return float((100 - 100/(1+rs)).iloc[-1])


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    return (tp * df["volume"]).cumsum() / df["volume"].cumsum()


def calc_macd(series: pd.Series, fast=12, slow=26, signal_period=9):
    ml = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    return ml, ml.ewm(span=signal_period, adjust=False).mean()


def calc_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"]-df["low"], (df["high"]-pc).abs(), (df["low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def calc_velocity(closes: pd.Series, bars: int = VELOCITY_BARS):
    needed = bars * 2
    if len(closes) < needed:
        return 0.0, 0.0
    recent, prior = closes.iloc[-bars:].values, closes.iloc[-needed:-bars].values
    if recent[0] == 0:
        return 0.0, 0.0
    vel = (recent[-1] - recent[0]) / recent[0] * 100
    rs = (recent[-1] - recent[0]) / (bars * recent[0])
    ps = (prior[-1] - prior[0]) / (bars * prior[0]) if prior[0] != 0 else 0.0
    return round(vel, 3), round(rs/ps if abs(ps) >= 1e-8 else 1.0, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# TICK CANDLE BUILDER (static — for REST trade data fallback)
# ═══════════════════════════════════════════════════════════════════════════════

def build_tick_candles(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Build tick candles from raw trade data — identical to backtest."""
    prices = trades_df["price"].to_numpy(dtype=np.float64)
    sizes  = trades_df["volume"].to_numpy(dtype=np.float64)
    times  = trades_df.index.to_numpy()

    candles = []
    accum_start = 0
    open_time   = times[0]
    open_price  = prices[0]

    for i in range(len(prices)):
        age_sec  = (times[i] - open_time) / np.timedelta64(1, "s")
        n_trades = i - accum_start + 1
        if n_trades >= TICK_CANDLE_SIZE or age_sec >= TICK_CANDLE_MAX_SEC:
            sp, ss = prices[accum_start:i+1], sizes[accum_start:i+1]
            total_v = ss.sum()
            if total_v >= MIN_TICK_CANDLE_VOL:
                candles.append({
                    "timestamp": open_time,
                    "open":      open_price,
                    "high":      sp.max(),
                    "low":       sp.min(),
                    "close":     sp[-1],
                    "volume":    total_v,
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
# LIVE TICK CANDLE ENGINE (from WebSocket trade ticks)
# ═══════════════════════════════════════════════════════════════════════════════

def _close_tick_candle(symbol: str) -> None:
    """Close the current open tick candle for symbol. Must be called with _tick_lock held."""
    candle = tick_candle_open.get(symbol)
    trades = tick_accum.get(symbol, [])
    if not candle or not trades:
        return

    prices = [t[0] for t in trades]
    sizes  = [t[1] for t in trades]
    ts     = candle["open_time"]
    total_vol = float(sum(sizes))

    if total_vol < MIN_TICK_CANDLE_VOL:
        tick_accum[symbol]       = []
        tick_candle_open[symbol] = None
        return

    row = pd.DataFrame([{
        "open":        candle["open"],
        "high":        max(prices),
        "low":         min(prices),
        "close":       prices[-1],
        "volume":      total_vol,
        "trade_count": len(trades),
        "vwap_candle": sum(p * s for p, s in zip(prices, sizes)) / max(total_vol, 1e-9),
    }], index=pd.DatetimeIndex([pd.Timestamp(ts).tz_localize("UTC")
                                 if pd.Timestamp(ts).tzinfo is None
                                 else pd.Timestamp(ts).tz_convert("UTC")]))

    existing = live_bars_buffer.get(symbol)
    if existing is None or existing.empty:
        live_bars_buffer[symbol] = row
    else:
        combined = pd.concat([existing, row])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined.sort_index(inplace=True)
        live_bars_buffer[symbol] = combined.iloc[-MAX_ROLLING_BARS:]

    bars_cache.pop(symbol, None)
    tick_accum[symbol]       = []
    tick_candle_open[symbol] = None


def _on_tick(symbol: str, price: float, size: float, ts) -> None:
    """Process one trade tick. Closes candle when N trades or N seconds elapsed."""
    now_utc = datetime.now(timezone.utc)
    with _tick_lock:
        if not tick_candle_open.get(symbol):
            tick_candle_open[symbol] = {"open": price, "open_time": now_utc}
        if symbol not in tick_accum:
            tick_accum[symbol] = []

        tick_accum[symbol].append((price, size, now_utc))

        n_trades = len(tick_accum[symbol])
        age_sec  = (now_utc - tick_candle_open[symbol]["open_time"]).total_seconds()
        if n_trades >= TICK_CANDLE_SIZE or age_sec >= TICK_CANDLE_MAX_SEC:
            _close_tick_candle(symbol)


def flush_stale_tick_candles() -> None:
    """Close any candles open longer than TICK_CANDLE_MAX_SEC."""
    now_utc = datetime.now(timezone.utc)
    with _tick_lock:
        for symbol, candle in list(tick_candle_open.items()):
            if candle is None:
                continue
            age_sec = (now_utc - candle["open_time"]).total_seconds()
            if age_sec >= TICK_CANDLE_MAX_SEC and tick_accum.get(symbol):
                _close_tick_candle(symbol)


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL SCORING (identical logic to backtest_tickv6)
# ═══════════════════════════════════════════════════════════════════════════════

def score_context_signals(df, current_price, session_open_price, intraday_pct, rvol=0.0):
    if df is None or len(df) < 60:
        return 0.0, [], False, False
    delta, notes, n = 0.0, [], len(df)-1
    smf = False

    lo3h = float(df["low"].iloc[-180:].min()) if len(df)>=180 else float(df["low"].min())
    base = min(session_open_price, lo3h) if session_open_price > 0 else lo3h
    if base > 0 and (current_price-base)/base*100 >= SESSION_MOMENTUM_BONUS_THRESHOLD:
        score_adj = BULL_WEIGHTS.get("SessionMomentum", -1.5)
        delta += score_adj; notes.append("SessionMomentum"); smf = True

    bph = 60
    if len(df) >= bph*2:
        cv = float(df["volume"].iloc[-bph:].sum())
        pv = float(df["volume"].iloc[-bph*2:-bph].sum())
        if pv > 0 and cv > pv:
            notes.append("HourlyRVOLTrend")
            if rvol >= HOURLY_RVOL_TREND_PENALTY_RVOL:
                delta += HOURLY_RVOL_TREND_PENALTY
            else:
                delta += HOURLY_RVOL_TREND_BONUS

    atr_blocked = False
    if session_open_price > 0 and len(df) >= ATR_PERIOD:
        av = float(calc_atr(df).iloc[-1])
        if av > 0 and (current_price-session_open_price)/av > ATR_EXTENSION_PENALTY_THRESHOLD:
            notes.append("ATRExtension")
            if ATR_EXTENSION_HARD_BLOCK:
                atr_blocked = True
            else:
                delta += ATR_EXTENSION_PENALTY

    # WF rec #6: HTFAlignment weight=0.0, still tracked for ML
    try:
        df15 = df.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
        if len(df15) >= 20:
            e9  = float(df15["close"].ewm(span=9, adjust=False).mean().iloc[-1])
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

    return round(delta, 1), notes, atr_blocked, smf


def score_5min_signals(df5):
    if df5 is None or len(df5) < FIVEMIN_BARS_REQUIRED:
        return 0.0, [], True
    df5 = df5.copy()
    df5["vwap"]  = calc_vwap(df5)
    df5["ema9"]  = df5["close"].ewm(span=9, adjust=False).mean()
    df5["ema20"] = df5["close"].ewm(span=20, adjust=False).mean()
    o, c, h = df5["open"].values, df5["close"].values, df5["high"].values
    v, vwap = df5["volume"].values, df5["vwap"].values
    ema9, ema20 = df5["ema9"].values, df5["ema20"].values
    n = len(df5)-1
    bull, bear, score = [], [], 0.0

    if n>=3:
        s9  = (ema9[n]-ema9[n-3])/ema9[n-3]*100 if ema9[n-3] != 0 else 0
        s20 = (ema20[n]-ema20[n-3])/ema20[n-3]*100 if ema20[n-3] != 0 else 0
        if ema9[n] > ema20[n] and s9 > 0 and s20 > 0:
            score += BULL_WEIGHTS["5MinTrend"]; bull.append("5MinTrend")

    if n >= FIVEMIN_VWAP_HOLD_BARS and all(c[n-i] > vwap[n-i] for i in range(FIVEMIN_VWAP_HOLD_BARS)):
        score += BULL_WEIGHTS["5MinVWAPHold"]; bull.append("5MinVWAPHold")

    if n >= FIVEMIN_HIGHER_HIGHS_N and all(h[n-i] > h[n-i-1] for i in range(FIVEMIN_HIGHER_HIGHS_N-1)):
        score += BULL_WEIGHTS["5MinHigherHighs"]; bull.append("5MinHigherHighs")

    ps = min(5, n)
    if ps >= 2:
        ap = float(df5["volume"].iloc[-(ps+1):-1].mean())
        if ap > 0 and float(v[n]) >= FIVEMIN_VOL_BUILD_MULT*ap:
            score += BULL_WEIGHTS["5MinVolBuild"]; bull.append("5MinVolBuild")

    if n >= FIVEMIN_3WS_BARS:
        if all(c[n-i] > o[n-i] for i in range(FIVEMIN_3WS_BARS)) and \
           all(c[n-i] > c[n-i-1] for i in range(FIVEMIN_3WS_BARS-1)):
            score += BULL_WEIGHTS["5Min3WhiteSoldiers"]; bull.append("5Min3WhiteSoldiers")

    if n >= RSI_PERIOD:
        r5 = calc_rsi(df5["close"])
        if FIVEMIN_RSI_MIN <= r5 <= FIVEMIN_RSI_MAX:
            score += BULL_WEIGHTS["5MinRSIBullish"]; bull.append("5MinRSIBullish")

    body = abs(c[n]-o[n]); uw = h[n]-max(c[n], o[n]); pr = c[n] if c[n] > 0 else 1.0
    if (body/pr) <= FIVEMIN_SHOOT_BODY_MAX and uw >= FIVEMIN_SHOOT_WICK_MULT*max(body, 1e-9):
        bear.append("5MinShootingStar")
    if n >= 2:
        c0,o0,c1,o1,c2,o2 = c[n-2],o[n-2],c[n-1],o[n-1],c[n],o[n]
        if c0>o0 and (c0-o0)>c[n]*0.003 and abs(c1-o1)<abs(c0-o0)*0.4 and c2<o2 and c2<(o0+c0)/2:
            bear.append("5MinEveningStar")
    if n>=1 and c[n-1]>o[n-1] and c[n]<o[n] and o[n]>=c[n-1] and c[n]<=o[n-1]:
        bear.append("5MinBearEngulf")

    gate = (bool(bull) and not bool(bear)) if FIVEMIN_GATE_REQUIRED else True
    return round(score, 1), bull+bear, gate


def score_bull_signals(tick_df, df5, gap_up_pct, session_open_price, intraday_pct, rvol=0.0):
    empty = (0.0, [], None, True, WEIGHTED_THRESHOLD, 0.0, [], 0.0, 0.0, [], False, False, True)
    if tick_df is None or len(tick_df) < 30:
        return empty

    df = tick_df.copy()
    df["vwap"]  = calc_vwap(df)
    df["ema9"]  = df["close"].ewm(span=9, adjust=False).mean()
    bbm  = df["close"].ewm(span=20, adjust=False).mean()
    bbs  = df["close"].rolling(20).std()
    bbu  = bbm + 2*bbs
    bbw  = (bbu-(bbm-2*bbs))/bbm

    o, h, c, v = df["open"].values, df["high"].values, df["close"].values, df["volume"].values
    vwap, ema9 = df["vwap"].values, df["ema9"].values
    n = len(df)-1
    score, fired = 0.0, []

    av = v[:-1].mean() if n > 0 else v[0]
    if av > 0 and v[n] >= MIN_1M_RVOL*av:
        score += BULL_WEIGHTS["VolSurge"]; fired.append("VolSurge")

    if n>=1 and c[n-1]<o[n-1] and c[n]>o[n] and o[n]<=c[n-1] and c[n]>=o[n-1]:
        score += BULL_WEIGHTS["BullEngulf"]; fired.append("BullEngulf")

    if n>=1 and c[n-1]<vwap[n-1] and c[n]>vwap[n]*(1+VWAP_DEV_MIN_PCT):
        score += BULL_WEIGHTS["VWAPReclaim"]; fired.append("VWAPReclaim")

    if n > 0 and c[n] > h[:n].max():
        score += BULL_WEIGHTS["IntradayBreakout"]; fired.append("IntradayBreakout")

    if n >= 3:
        sl = (ema9[n]-ema9[n-3])/ema9[n-3]*100 if ema9[n-3] != 0 else 0
        if c[n] > ema9[n] and sl > 0.1:
            score += BULL_WEIGHTS["EMA9Bullish"]; fired.append("EMA9Bullish")

    if n >= 20:
        sq = bbw.iloc[-20:].quantile(0.20)
        if bbw.iloc[n] < sq and c[n] > bbu.iloc[n]:
            score += BULL_WEIGHTS["BollingerBreak"]; fired.append("BollingerBreak")

    vel_pct, accel = calc_velocity(df["close"])
    if vel_pct >= MIN_VELOCITY_PCT and vel_pct <= MAX_VELOCITY_PCT and accel >= VELOCITY_ACCEL_RATIO and vel_pct > 0:
        score += BULL_WEIGHTS["Velocity"]; fired.append("Velocity")

    if n >= TICK_MOMENTUM_BARS:
        if all(c[n-i] > o[n-i] for i in range(TICK_MOMENTUM_BARS)) and \
           all(c[n-i] > c[n-i-1] for i in range(TICK_MOMENTUM_BARS-1)):
            score += BULL_WEIGHTS["TickMomentumConsistency"]; fired.append("TickMomentumConsistency")

    if gap_up_pct >= 5.0:
        score += BULL_WEIGHTS["GapUp"]; fired.append("GapUp")
    elif 0.0 <= gap_up_pct < 5.0:
        score += BULL_WEIGHTS["GapFlat"]; fired.append("GapFlat")

    # GapDownReversal — counter-trend momentum
    if gap_up_pct <= -5.0 and intraday_pct >= 10.0:
        score += BULL_WEIGHTS["GapDownReversal"]; fired.append("GapDownReversal")

    mfp = None
    if n >= 10:
        rs2 = max(1, n//5); tm = c[n]-c[0]; rm = c[n]-c[n-rs2]
        if tm > 0:
            mfp = round(rm/tm*100, 1)
            if mfp < 10.0:
                score += -1.5; fired.append("MoveFreshness")

    if n >= 35:
        macd_line, macd_sig = calc_macd(df["close"])
        ml_vals = macd_line.values
        ms_vals = macd_sig.values
        if ml_vals[n-1] < ms_vals[n-1] and ml_vals[n] >= ms_vals[n]:
            score += BULL_WEIGHTS["MACDBullish"]; fired.append("MACDBullish")
        # MACD Histogram Rising — momentum acceleration
        hist = ml_vals - ms_vals
        if (hist[n] > 0 and n >= 3 and
                hist[n] > hist[n-1] > hist[n-2]):
            score += BULL_WEIGHTS["MACDHistRising"]; fired.append("MACDHistRising")

    ctx_delta, ctx_notes, atr_blocked, smf = score_context_signals(
        df, c[n], session_open_price, intraday_pct, rvol=rvol)
    if ctx_delta != 0.0:
        score += ctx_delta
    fired.extend(ctx_notes)

    eff_thr = TIERED_THRESHOLD_RAISED if intraday_pct >= TIERED_THRESHOLD_INTRADAY_PCT else WEIGHTED_THRESHOLD

    fm_score, fm_fired, fm_gate = score_5min_signals(df5)
    if fm_score > 0:
        score += fm_score; fired.extend(fm_fired)

    # WF rec #6: HigherHighsNoVWAP tracked for ML but no penalty
    if "5MinHigherHighs" in fired and "5MinVWAPHold" not in fired:
        fired.append("HigherHighsNoVWAP")

    gate = True
    if atr_blocked:             gate = False
    if SESSION_MOMENTUM_GATE and not smf: gate = False
    if FIVEMIN_GATE_REQUIRED and not fm_gate: gate = False

    if not any(s in fired for s in {"VolSurge", "5Min3WhiteSoldiers", "5MinHigherHighs", "BullEngulf"}):
        score -= 2.0

    return (round(score, 1), fired, mfp, gate, eff_thr,
            round(fm_score, 1), fm_fired, round(vel_pct, 3),
            round(ctx_delta, 1), ctx_notes, atr_blocked, smf, fm_gate)


def score_bear_signals(df, latest_price):
    if df is None or len(df) < 80:
        return 0.0, []
    df = df.copy()
    df["vwap"]  = calc_vwap(df)
    df["ema8"]  = df["close"].ewm(span=8, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    ml, sl = calc_macd(df["close"]); df["macd"] = ml; df["signal"] = sl
    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    v = df["volume"].values; vwap = df["vwap"].values
    e8, e20 = df["ema8"].values, df["ema20"].values
    macd, sig = df["macd"].values, df["signal"].values
    n = len(df)-1; score, reas = 0.0, []

    if n>=1 and macd[n-1]>=sig[n-1] and macd[n]<sig[n]:
        score += BEAR_WEIGHTS["MACDCross"]; reas.append("MACDCross")
    if n>=1 and e8[n-1]>=e20[n-1] and e8[n]<e20[n]:
        score += BEAR_WEIGHTS["EMA8xEMA20"]; reas.append("EMA8xEMA20")
    if n>=1 and c[n-1]>=vwap[n-1] and c[n]<vwap[n]:
        score += BEAR_WEIGHTS["VWAPReject"]; reas.append("VWAPReject")
    if n>=1 and c[n-1]>o[n-1] and c[n]<o[n] and o[n]>=c[n-1] and c[n]<=o[n-1]:
        score += BEAR_WEIGHTS["BearEngulf"]; reas.append("BearEngulf")
    av2 = float(df["volume"].iloc[:-1].mean()) if len(df) > 1 else float(v[0])
    if av2 > 0 and float(v[n]) < av2*0.5:
        score += BEAR_WEIGHTS["RVOLFade"]; reas.append("RVOLFade")
    if n >= 3:
        mp = max((c[n-i]-vwap[n-i])/vwap[n-i] for i in range(1, min(30, n+1)))
        cp = (c[n]-vwap[n])/vwap[n]
        if mp >= 0.03 and abs(cp) <= 0.005:
            score += BEAR_WEIGHTS["VWAPCollapse"]; reas.append("VWAPCollapse")
    if n >= TICK_VOL_DECEL_BARS*2:
        rv = [float(v[n-i]) for i in range(TICK_VOL_DECEL_BARS)]
        if all(rv[i] > rv[i+1] for i in range(TICK_VOL_DECEL_BARS-1)):
            pav = float(df["close"].iloc[-(TICK_VOL_DECEL_BARS*3):].mean())
            if c[n] > pav:
                score += BEAR_WEIGHTS["TickVolDecel"]; reas.append("TickVolDecel")
    if n >= TICK_SPREAD_BARS*2:
        rr = [(h[n-i]-l[n-i]) for i in range(TICK_SPREAD_BARS)]
        pr2 = [(h[n-TICK_SPREAD_BARS-i]-l[n-TICK_SPREAD_BARS-i]) for i in range(TICK_SPREAD_BARS)]
        ar, ap2 = sum(rr)/TICK_SPREAD_BARS, sum(pr2)/TICK_SPREAD_BARS
        if ap2 > 0 and ar > ap2*1.5 and c[n] <= c[n-TICK_SPREAD_BARS]*1.002:
            score += BEAR_WEIGHTS["TickSpread"]; reas.append("TickSpread")
    if n >= 5:
        rc = c[n-4:n+1]; rh = h[n-4:n+1]
        if (rc[-1]-rc[0])/rc[0] <= 0.002 and max(rh) == rh[0] and v[n] < v[n-1]*0.7:
            score += BEAR_WEIGHTS["TickMomentumStall"]; reas.append("TickMomentumStall")

    return round(score, 1), reas


# ═══════════════════════════════════════════════════════════════════════════════
# UNIVERSE + SESSION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_tradable_symbols() -> List[str]:
    """Fetch the full US equity universe from Alpaca."""
    cached = _us_universe_cache.get("US")
    if cached is not None:
        return cached

    def _fetch():
        assets = trading_client.get_all_assets(GetAssetsRequest(
            asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE
        ))
        return [a.symbol for a in assets
                if a.tradable and '.' not in a.symbol and "'" not in a.symbol]

    log.info("Fetching tradable universe from Alpaca...")
    tickers = with_retry(_fetch, label="get_symbols(US)")
    if tickers is None:
        return []

    _us_universe_cache["US"] = tickers
    log.info(f"{len(tickers):,} tradable US equities loaded")
    return tickers


def get_snapshots(symbols: List[str]) -> dict:
    """Fetch Alpaca snapshots for a batch of symbols."""
    def _fetch():
        req = StockSnapshotRequest(symbol_or_symbols=symbols)
        return data_client.get_stock_snapshot(req)
    result = with_retry(_fetch, label=f"snapshots({symbols[0]}...{symbols[-1]})")
    return result or {}


def get_daily_bars_for_rvol(symbol: str) -> Optional[float]:
    """Compute RVOL (today's projected volume / 20-day ADV) from daily bars.

    Time-adjusts today's partial volume so that pre-market and early-session
    runners aren't penalised for the day not being over yet.  This mirrors
    the backtest which sees the full day's volume."""
    def _fetch():
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=datetime.now(timezone.utc) - timedelta(days=35),
            limit=22,
        )
        bars = data_client.get_stock_bars(req)
        try:
            df = bars.df
        except AttributeError:
            return None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        if len(df) < 2:
            return None
        adv20     = df["volume"].iloc[:-1].tail(20).mean()
        today_vol = df["volume"].iloc[-1]
        if adv20 <= 0:
            return None
        projected = today_vol * _session_volume_factor()
        return float(projected / adv20)

    return with_retry(_fetch, label=f"daily_bars({symbol})")


# ═══════════════════════════════════════════════════════════════════════════════
# SNAPSHOT SCANNER (Stage 1 — replaces scan_for_movers)
# ═══════════════════════════════════════════════════════════════════════════════

def run_snapshot_scan(tickers: List[str]) -> List[dict]:
    """Stage 1: scan full universe using Alpaca snapshots.
    Returns candidates list sorted by intraday% with rvol + rsi attached."""
    log.info(f"Scanning {len(tickers):,} symbols via snapshots...")

    raw_candidates = []
    batches = list(chunk_list(tickers, SNAPSHOT_BATCH_SIZE))
    n_checked = n_price_fail = n_intra_fail = n_data_fail = n_vol_fail = 0

    for batch in batches:
        if exit_flag.is_set():
            break
        snaps = get_snapshots(batch)

        for symbol, snap in snaps.items():
            try:
                daily  = snap.daily_bar
                prev   = snap.previous_daily_bar
                latest = snap.latest_trade
                if daily is None or prev is None or latest is None:
                    n_data_fail += 1
                    continue

                price      = float(latest.price)
                today_open = float(daily.open)
                prev_close = float(prev.close)
                today_vol  = float(daily.volume)
                n_checked += 1

                if price < MIN_PRICE or price > MAX_PRICE:
                    n_price_fail += 1
                    continue
                if today_open <= 0 or prev_close <= 0:
                    continue

                intraday_pct = (price - today_open) / today_open * 100
                gap_up_pct   = (today_open - prev_close) / prev_close * 100

                qualifies_intraday = intraday_pct >= MIN_INTRADAY_PCT
                qualifies_gap_up   = (MIN_GAP_UP_PCT > 0
                                      and gap_up_pct >= MIN_GAP_UP_PCT
                                      and intraday_pct >= 0)
                if not (qualifies_intraday or qualifies_gap_up):
                    n_intra_fail += 1
                    continue

                # Dollar volume quality filter (time-adjusted)
                session_min   = _session_elapsed_regular_min()
                dollar_vol_5m = price * today_vol * (5 / session_min)
                if dollar_vol_5m < MIN_DOLLAR_VOL_5MIN:
                    n_vol_fail += 1
                    continue

                raw_candidates.append({
                    "symbol":       symbol,
                    "price":        round(price, 2),
                    "intraday_pct": round(intraday_pct, 2),
                    "gap_up_pct":   round(gap_up_pct, 2),
                    "today_vol":    today_vol,
                    "dollar_vol_5m": dollar_vol_5m,
                })
            except Exception:
                continue

        time.sleep(0.2)

    log.info(f"Scan: {n_checked:,} checked -> {len(raw_candidates)} movers "
             f"(filtered: price={n_price_fail} vol={n_vol_fail} move={n_intra_fail} data={n_data_fail})")

    raw_candidates.sort(key=lambda x: x["intraday_pct"] + x["gap_up_pct"] * 0.5, reverse=True)
    top = raw_candidates[:30]
    final_candidates = []

    vol_factor = _session_volume_factor()
    n_rvol_fail = n_bars_fail = n_rsi_fail = 0

    for c in top:
        if exit_flag.is_set():
            break
        symbol = c["symbol"]
        rvol = get_daily_bars_for_rvol(symbol)
        if rvol is None or rvol < MIN_RVOL:
            n_rvol_fail += 1
            log.debug(f"  -- {symbol:6s} RVOL reject: {rvol or 0:.1f}x < {MIN_RVOL} "
                      f"(proj×{vol_factor:.1f}) +{c['intraday_pct']:+.1f}%")
            continue

        # RSI check using whatever bars are available
        bars_df = get_intraday_bars(symbol)
        if bars_df is None or len(bars_df) < RSI_PERIOD + 1:
            n_bars_fail += 1
            n_bars = 0 if bars_df is None else len(bars_df)
            log.debug(f"  -- {symbol:6s} bars reject: {n_bars} bars < {RSI_PERIOD+1} needed")
            continue
        rsi = calc_rsi(bars_df["close"])
        if rsi > MAX_RSI_ENTRY or rsi < MIN_RSI_ENTRY:
            n_rsi_fail += 1
            log.debug(f"  -- {symbol:6s} RSI reject: {rsi:.1f} (need {MIN_RSI_ENTRY}-{MAX_RSI_ENTRY})")
            continue

        c["rvol"] = round(rvol, 1)
        c["rsi"]  = round(rsi, 1)
        final_candidates.append(c)

        gap_tag = f"  GAP+{c['gap_up_pct']:.1f}%" if c["gap_up_pct"] >= MIN_GAP_UP_PCT > 0 else ""
        log.info(f"  >> {symbol:6s}  +{c['intraday_pct']:+.1f}%  "
                 f"RVOL:{rvol:.1f}x  RSI:{rsi:.0f}{gap_tag}")
        time.sleep(0.3)

    final_candidates.sort(key=lambda x: x["intraday_pct"], reverse=True)
    if final_candidates:
        log.info(f"{len(final_candidates)} candidate(s) -> watchlist")
    else:
        log.info(f"No movers passed RVOL/RSI gate "
                 f"(rvol={n_rvol_fail} bars={n_bars_fail} rsi={n_rsi_fail} "
                 f"vol_factor={vol_factor:.1f}x)")
    return final_candidates


# ═══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET STREAM MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def _make_trade_handler():
    """Trade tick handler: feeds _on_tick + updates live_prices + wakes sell loop."""
    async def _handler(trade):
        symbol = trade.symbol
        price  = float(trade.price)
        size   = float(getattr(trade, "size", 0) or 0)
        ts     = getattr(trade, "timestamp", None)

        live_prices[symbol] = price

        def _process():
            _on_tick(symbol, price, size, ts)
        threading.Thread(target=_process, daemon=True).start()

        if symbol in positions:
            ws_sell_check_event.set()

    return _handler


async def _on_trade_update(data):
    """TradingStream fill handler — log fills."""
    event = getattr(data, "event", "")
    order = getattr(data, "order", None)
    if order is None:
        return
    symbol = order.symbol
    side   = str(order.side).upper()

    if event in ("fill", "partial_fill") and "BUY" in side:
        fill_price = float(order.filled_avg_price or 0)
        if fill_price > 0:
            log.info(f"  >> Filled: BUY {symbol} @ ${fill_price:.4f}")
    elif event == "fill" and "SELL" in side:
        currently_selling.discard(symbol)
        live_bars_buffer.pop(symbol, None)
        bars_cache.pop(symbol, None)
        fivemin_bars_cache.pop(symbol, None)
        live_prices.pop(symbol, None)
        log.info(f"  >> Filled: SELL {symbol} -- position closed")


def ws_subscribe_symbols(symbols: List[str], feed_type: str = "trades"):
    """Subscribe symbols to WS trade ticks."""
    if not USE_WEBSOCKETS or _stock_stream is None:
        return

    current = _ws_us_subscribed.setdefault(feed_type, set())
    new_set = set(symbols)
    to_add  = new_set - current

    if not to_add:
        return

    try:
        if feed_type == "trades":
            _stock_stream.subscribe_trades(_make_trade_handler(), *to_add)
            log.info(f"  >> WS tick sub: {', '.join(sorted(to_add))}")
        _ws_us_subscribed[feed_type] = current | to_add
    except Exception as e:
        log.warning(f"WS subscribe error ({feed_type}): {e}")


def ws_unsubscribe_symbols(symbols: List[str], feed_type: str = "trades"):
    """Unsubscribe symbols from WS."""
    if not USE_WEBSOCKETS or _stock_stream is None:
        return

    current = _ws_us_subscribed.get(feed_type, set())
    to_drop = set(symbols) & current
    if not to_drop:
        return

    try:
        if feed_type == "trades":
            _stock_stream.unsubscribe_trades(*to_drop)
        _ws_us_subscribed[feed_type] = current - to_drop
    except Exception as e:
        log.warning(f"WS unsubscribe error ({feed_type}): {e}")


def start_websocket_streams():
    """Start WS streams + sell loop as daemon threads."""
    global _stock_stream, _trading_stream
    if not USE_WEBSOCKETS:
        return

    _stock_stream = StockDataStream(ALPACA_API_KEY, ALPACA_API_SECRET)
    threading.Thread(target=_stock_stream.run, daemon=True, name="ws-stock").start()

    _trading_stream = TradingStream(ALPACA_API_KEY, ALPACA_API_SECRET, paper=PAPER_TRADING)
    _trading_stream.subscribe_trade_updates(_on_trade_update)
    threading.Thread(target=_trading_stream.run, daemon=True, name="ws-trading").start()

    log.info("WebSocket streams connected (stocks + order fills)")

    # Two-tier sell loop
    def _ws_sell_loop():
        while not exit_flag.is_set():
            ws_sell_check_event.wait(timeout=SELL_CHECK_INTERVAL_SEC)
            ws_sell_check_event.clear()
            if exit_flag.is_set():
                return
            if not positions:
                continue

            # Tier 1: fast in-memory stop check
            for sym, pos in list(positions.items()):
                if sym not in live_prices:
                    continue
                latest = live_prices[sym]
                pos.peak = max(pos.peak, latest)
                mg = (pos.peak - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0

                atr_trail = (2.5 * pos.entry_atr / pos.entry_price) if (pos.entry_price > 0 and pos.entry_atr > 0) else TRAIL_PCT
                initial_trail = max(TRAIL_PCT, atr_trail)
                tp = (STAGE_3_TRAIL_PCT if mg >= STAGE_3_GAIN_PCT else
                      STAGE_2_TRAIL_PCT if mg >= STAGE_2_GAIN_PCT else
                      STAGE_1_TRAIL_PCT if mg >= STAGE_1_GAIN_PCT else initial_trail)

                if mg >= 0.20:
                    hard_floor = pos.entry_price * 1.12
                elif mg >= 0.10:
                    hard_floor = pos.entry_price * 1.06
                elif mg >= BREAKEVEN_LOCK_PCT:
                    hard_floor = pos.entry_price * 1.002  # breakeven lock once peak >= 2%
                else:
                    hard_floor = pos.entry_price * (1 - HARD_STOP_PCT)
                estop = max(hard_floor, pos.peak * (1 - tp))
                gp = (latest - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0
                hm = (datetime.now(timezone.utc) - pos.entry_time).total_seconds() / 60

                # Emergency exit — gap-through protection
                if gp <= -MAX_LOSS_CAP_PCT:
                    log.info(f"  >> WS MAX LOSS CAP: {sym} ${latest:.2f} ({gp*100:+.1f}%)")
                    _execute_sell(sym, latest, "max_loss_cap")
                    break
                # First 60 sec: only hard stop active, no trailing stop
                elif hm < MIN_HOLD_BEFORE_TRAIL_MIN:
                    if latest <= pos.entry_price * (1 - HARD_STOP_PCT):
                        log.info(f"  >> WS HARD STOP (min-hold): {sym} ${latest:.2f}")
                        _execute_sell(sym, latest, "stop")
                        break
                elif latest <= estop:
                    log.info(f"  >> WS STOP HIT: {sym} ${latest:.2f} <= ${estop:.2f}")
                    _execute_sell(sym, latest, "stop")
                    break

            # Tier 2: full check at heartbeat interval (handled in main loop)

    threading.Thread(target=_ws_sell_loop, daemon=True, name="ws-sells").start()


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_todays_trades(symbol: str) -> Optional[pd.DataFrame]:
    """Fetch today's raw trade data for tick candle construction (REST fallback)."""
    try:
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        req = StockTradesRequest(
            symbol_or_symbols=symbol,
            start=today,
            end=datetime.now(timezone.utc),
            feed="sip",
        )
        data = data_client.get_stock_trades(req)
        df = data.df
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[["price", "size"]].rename(columns={"size": "volume"})
        df = df[df["volume"] > 0]
        return df
    except Exception as e:
        log.warning(f"Trade fetch failed for {symbol}: {e}")
        return None


def get_intraday_bars(symbol: str) -> Optional[pd.DataFrame]:
    """Get intraday bars, prioritising live tick candles from WS buffer.

    Priority:
      1. Live tick candles (once MIN_TICK_BARS accumulated)
      2. REST bootstrap blended with live tick candles
      3. REST raw trades -> build_tick_candles (fallback)
    """
    with _tick_lock:
        live      = live_bars_buffer.get(symbol)
        live_copy = live.copy() if (live is not None and not live.empty) else None

    # Pure live tick candles (enough data)
    if live_copy is not None and len(live_copy) >= MIN_TICK_BARS:
        return live_copy

    # Blend REST + live tick candles
    if live_copy is not None and len(live_copy) > 0 and TICK_REST_BOOTSTRAP:
        now    = time.time()
        cached = bars_cache.get(symbol)
        if cached and now - cached[1] < CACHE_TTL_SEC:
            rest_df = cached[0]
        else:
            rest_df = _fetch_rest_1min_bars(symbol)
            if rest_df is not None:
                bars_cache[symbol] = (rest_df.copy(), now)
        if rest_df is not None:
            cutoff    = live_copy.index[0]
            rest_tail = rest_df[rest_df.index < cutoff]
            blended   = pd.concat([rest_tail, live_copy])
            blended   = blended[~blended.index.duplicated(keep="last")]
            blended.sort_index(inplace=True)
            return blended
        return live_copy

    # Pure REST fallback: fetch raw trades and build tick candles
    now    = time.time()
    cached = bars_cache.get(symbol)
    if cached and now - cached[1] < CACHE_TTL_SEC:
        return cached[0].copy()

    trades_df = fetch_todays_trades(symbol)
    if trades_df is not None and not trades_df.empty:
        df = build_tick_candles(trades_df)
        if not df.empty:
            bars_cache[symbol] = (df.copy(), now)
            return df

    return None


def _fetch_rest_1min_bars(symbol: str) -> Optional[pd.DataFrame]:
    """Fetch 1-min REST bars for bootstrap."""
    def _fetch():
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=start, limit=480,
        )
        bars = data_client.get_stock_bars(req)
        try:
            df = bars.df
        except AttributeError:
            return None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.index   = pd.to_datetime(df.index, utc=True)
        df.columns = [col.lower() for col in df.columns]
        return df
    return with_retry(_fetch, label=f"rest_bars_1min({symbol})")


def get_fivemin_bars(symbol: str) -> Optional[pd.DataFrame]:
    """Fetch and cache 5-min REST bars for symbol."""
    now = time.time()
    cached = fivemin_bars_cache.get(symbol)
    if cached and now - cached[1] < FIVEMIN_CACHE_TTL_SEC:
        return cached[0].copy()

    def _fetch():
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=start, limit=100,
        )
        bars = data_client.get_stock_bars(req)
        try:
            df = bars.df
        except AttributeError:
            return None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.index   = pd.to_datetime(df.index, utc=True)
        df.columns = [col.lower() for col in df.columns]
        return df

    df = with_retry(_fetch, label=f"fivemin_bars({symbol})")
    if df is not None:
        fivemin_bars_cache[symbol] = (df.copy(), now)
    return df


def fetch_bars(symbol: str, timeframe: str, days: int = 1) -> Optional[pd.DataFrame]:
    """Fetch intraday bars (1min or 5min) for today (REST, uncached)."""
    try:
        start = datetime.now(timezone.utc) - timedelta(days=days)
        tf = TimeFrame(1 if timeframe == "1min" else 5, TimeFrameUnit.Minute)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=datetime.now(timezone.utc),
            feed="sip",
        )
        data = data_client.get_stock_bars(req)
        df = data.df
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.index = pd.to_datetime(df.index, utc=True)
        df.columns = [c.lower() for c in df.columns]
        df = df[["open", "high", "low", "close", "volume"]]
        return df
    except Exception as e:
        log.warning(f"Bar fetch failed for {symbol} {timeframe}: {e}")
        return None


def fetch_prev_close(symbol: str) -> Optional[float]:
    """Get previous day's close price."""
    try:
        end = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        start = end - timedelta(days=5)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start, end=end,
        )
        data = data_client.get_stock_bars(req)
        df = data.df
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        return float(df["close"].iloc[-1])
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class Position:
    """Tracks one open position with entry state and exit logic."""

    def __init__(self, symbol: str, entry_price: float, shares: int,
                 bull_score: float, bull_fired: list, rvol: float,
                 intraday_pct: float, entry_atr: float, ml_features: dict):
        self.symbol           = symbol
        self.entry_price      = entry_price
        self.shares           = shares
        self.position_value   = shares * entry_price
        self.entry_time       = datetime.now(timezone.utc)
        self.peak             = entry_price
        self.bull_score       = bull_score
        self.bull_fired       = bull_fired
        self.rvol             = rvol
        self.intraday_pct     = intraday_pct
        self.entry_atr        = entry_atr
        self.ml_features      = ml_features
        self.last_new_high    = self.entry_time
        self.alpaca_order_id  = None

    def check_exit(self, current_price: float, tick_df=None, bars5m=None, bars1m=None) -> Optional[str]:
        """Check exit conditions. Returns exit reason string or None."""
        self.peak = max(self.peak, current_price)
        mg = (self.peak - self.entry_price) / self.entry_price
        hm = (datetime.now(timezone.utc) - self.entry_time).total_seconds() / 60

        # WF rec #2: ATR-based initial trail
        atr_trail = (2.5 * self.entry_atr / self.entry_price) if (self.entry_price > 0 and self.entry_atr > 0) else TRAIL_PCT
        initial_trail = max(TRAIL_PCT, atr_trail)

        tp = (STAGE_3_TRAIL_PCT if mg >= STAGE_3_GAIN_PCT else
              STAGE_2_TRAIL_PCT if mg >= STAGE_2_GAIN_PCT else
              STAGE_1_TRAIL_PCT if mg >= STAGE_1_GAIN_PCT else initial_trail)

        if mg >= 0.20:
            hard_floor = self.entry_price * 1.12   # lock in 12% once peak >= 20%
        elif mg >= 0.10:
            hard_floor = self.entry_price * 1.06   # lock in 6% once peak >= 10%
        elif mg >= 0.02:
            hard_floor = self.entry_price * 1.002  # breakeven lock once peak >= 2%
        else:
            hard_floor = self.entry_price * (1 - HARD_STOP_PCT)

        estop = max(hard_floor, self.peak * (1 - tp))
        gp = (current_price - self.entry_price) / self.entry_price

        if gp <= -MAX_LOSS_CAP_PCT:
            return "max_loss_cap"   # emergency exit — gap-through protection
        if hm >= MAX_HOLD_MIN:
            return "max_hold"
        if hm < MIN_HOLD_BEFORE_TRAIL_MIN:
            # First 60 sec: only hard stop active, no trailing stop.
            if current_price <= self.entry_price * (1 - HARD_STOP_PCT):
                return "stop"
        elif current_price <= estop:
            return "stop"

        min_hold = EXTREME_RVOL_HOLD_MIN if self.rvol >= EXTREME_RVOL_THRESHOLD else MIN_HOLD_BEFORE_SOFT_EXIT_MIN
        if hm >= min_hold:
            # WF rec #5: Runner mode with lower threshold
            runner_mode = (self.rvol >= RUNNER_RVOL_THRESHOLD and mg >= 0.05)
            if not runner_mode:
                # Check EMA20 soft exits
                if bars5m is not None and len(bars5m) >= 20:
                    e20 = float(bars5m["close"].ewm(span=20, adjust=False).mean().iloc[-1])
                    if current_price <= e20:
                        return "ema5m_ema20"

                # 1-min and tick EMA20 fallbacks removed — backtest DATA showed
                # ema1m_ema20 (0% WR) and ema20 (18.8% WR) lost $2,010 combined.
                # Let trailing stop handle exits when 5-min bars unavailable.

                # Bear signal check
                if tick_df is not None:
                    bs, _ = score_bear_signals(tick_df, current_price)
                    if bs >= BEARISH_WEIGHTED_THRESHOLD:
                        return f"bear({bs:.1f})"

                # Momentum stall
                if gp >= 0.08:
                    stall_sec = (datetime.now(timezone.utc) - self.last_new_high).total_seconds()
                    if stall_sec > 90:
                        return "momentum_stall"

        if current_price >= self.peak:
            self.last_new_high = datetime.now(timezone.utc)

        return None


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

def _is_regular_session() -> bool:
    """Return True if we are inside regular market hours (9:30 AM – 4:00 PM EDT)."""
    now_utc = datetime.now(timezone.utc)
    now_min = now_utc.hour * 60 + now_utc.minute
    REG_OPEN  = 13 * 60 + 30   # 09:30 EDT = 13:30 UTC
    REG_CLOSE = 20 * 60         # 16:00 EDT = 20:00 UTC
    return REG_OPEN <= now_min < REG_CLOSE


def place_market_order(symbol: str, qty: int, side: OrderSide,
                       dry_run: bool = False,
                       limit_price: Optional[float] = None) -> Optional[str]:
    """Place an order via Alpaca. Returns order ID or None.

    During regular hours: market order.
    During extended hours (pre-market / after-hours): limit order with
    extended_hours=True, as required by Alpaca. If no limit_price is
    provided, the current live price (or last trade) is used with a
    small buffer (0.5% above for buys, 0.5% below for sells).
    """
    if dry_run:
        log.info(f"[DRY RUN] {side.value} {qty} {symbol}")
        return "DRY_RUN"

    try:
        if _is_regular_session():
            order_req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            log.info(f"Placing MARKET order: {side.value} {qty} {symbol}")
        else:
            # Extended hours — must use limit order
            if limit_price is None:
                # Use live price with buffer
                price = live_prices.get(symbol)
                if price is None:
                    # Fallback: fetch latest trade from Alpaca
                    try:
                        req = StockLatestTradeRequest(symbol_or_symbols=symbol)
                        resp = data_client.get_stock_latest_trade(req)
                        price = float(resp[symbol].price) if symbol in resp else None
                    except Exception:
                        price = None
                if price is None:
                    log.error(f"Cannot place extended-hours order for {symbol}: no price available")
                    return None
                # Buffer: 0.5% above for buy, 0.5% below for sell
                if side == OrderSide.BUY:
                    limit_price = round(price * 1.005, 2)
                else:
                    limit_price = round(price * 0.995, 2)

            order_req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                limit_price=limit_price,
                time_in_force=TimeInForce.DAY,
                extended_hours=True,
            )
            log.info(f"Placing LIMIT order (extended hours): {side.value} {qty} {symbol} @ ${limit_price:.2f}")

        order = trading_client.submit_order(order_req)
        log.info(f"Order submitted: {side.value} {qty} {symbol} -> {order.id}")
        return str(order.id)
    except Exception as e:
        log.error(f"Order failed: {side.value} {qty} {symbol}: {e}")
        return None


def get_account_equity() -> float:
    """Get current account equity from Alpaca."""
    try:
        account = trading_client.get_account()
        return float(account.equity)
    except Exception as e:
        log.error(f"Failed to get account: {e}")
        return 0.0


def get_current_positions() -> Dict[str, dict]:
    """Get all open positions from Alpaca."""
    try:
        pos_list = trading_client.get_all_positions()
        return {
            p.symbol: {
                "qty": int(p.qty),
                "avg_entry": float(p.avg_entry_price),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
                "current_price": float(p.current_price),
            }
            for p in pos_list
        }
    except Exception as e:
        log.error(f"Failed to get positions: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════════
# TRADE LOGGER
# ═══════════════════════════════════════════════════════════════════════════════

TRADE_LOG  = pathlib.Path("live_trades.csv")
MASTER_CSV = _BACKTEST_DIR / "master_trades.csv"

MASTER_FIELDNAMES = [
    "symbol", "date", "entry_time", "exit_time",
    "entry_price", "exit_price", "shares", "position_value",
    "gain_pct", "pnl_dollar", "hold_min",
    "peak_price", "max_gain_pct", "exit_reason",
    "bull_score", "bull_signals",
    "gap_up_pct", "intraday_pct_at_entry", "rvol",
    "ml_rvol", "ml_intraday_pct", "ml_gap_up_pct", "ml_velocity_pct",
    "ml_move_freshness_pct", "ml_rsi", "ml_fivemin_score",
    "ml_tick_bars", "ml_dvol_5m_est", "ml_big_boy_count",
    "ml_atr_extension", "ml_ctx_delta",
    "ml_pm_high_pct", "ml_gap_retention", "ml_entry_hour_utc",
    *[f"ml_sig_{s}" for s in ALL_SIGNAL_NAMES],
    "ml_label", "ml_label_10pct", "ml_label_20pct",
]


def log_trade(pos: Position, exit_price: float, exit_reason: str):
    """Log completed trade to live_trades.csv and append full ML row to master_trades.csv."""
    now_utc    = datetime.now(timezone.utc)
    pnl_pct    = (exit_price - pos.entry_price) / pos.entry_price
    pnl_dollar = pnl_pct * pos.position_value
    hold_min   = round((now_utc - pos.entry_time).total_seconds() / 60, 1)
    max_gain   = round((pos.peak - pos.entry_price) / pos.entry_price * 100, 2)

    # -- live_trades.csv (lightweight summary) --
    row = {
        "symbol": pos.symbol,
        "date": now_utc.strftime("%Y-%m-%d"),
        "entry_time": pos.entry_time.strftime("%H:%M:%S"),
        "exit_time": now_utc.strftime("%H:%M:%S"),
        "entry_price": round(pos.entry_price, 4),
        "exit_price": round(exit_price, 4),
        "shares": pos.shares,
        "position_value": round(pos.position_value, 2),
        "gain_pct": round(pnl_pct * 100, 3),
        "pnl_dollar": round(pnl_dollar, 2),
        "hold_min": hold_min,
        "peak_price": round(pos.peak, 4),
        "max_gain_pct": max_gain,
        "exit_reason": exit_reason,
        "bull_score": pos.bull_score,
        "rvol": round(pos.rvol, 1),
    }
    write_header = not TRADE_LOG.exists()
    with open(TRADE_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    # -- master_trades.csv (full ML feature row, same schema as backtest) --
    feats = pos.ml_features or {}
    sig_flags = {f"sig_{s}": (1 if s in pos.bull_fired else 0) for s in ALL_SIGNAL_NAMES}

    master_row = {
        "symbol": pos.symbol,
        "date": now_utc.strftime("%Y-%m-%d"),
        "entry_time": pos.entry_time.strftime("%H:%M:%S"),
        "exit_time": now_utc.strftime("%H:%M:%S"),
        "entry_price": round(pos.entry_price, 4),
        "exit_price": round(exit_price, 4),
        "shares": pos.shares,
        "position_value": round(pos.position_value, 2),
        "gain_pct": round(pnl_pct * 100, 3),
        "pnl_dollar": round(pnl_dollar, 2),
        "hold_min": hold_min,
        "peak_price": round(pos.peak, 4),
        "max_gain_pct": max_gain,
        "exit_reason": exit_reason,
        "bull_score": pos.bull_score,
        "bull_signals": "|".join(pos.bull_fired),
        "gap_up_pct": round(feats.get("gap_up_pct", 0.0), 2),
        "intraday_pct_at_entry": round(feats.get("intraday_pct_at_entry", 0.0), 2),
        "rvol": round(pos.rvol, 1),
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
        **{f"ml_sig_{s}": sig_flags.get(f"sig_{s}", 0) for s in ALL_SIGNAL_NAMES},
        "ml_label":     1 if pnl_pct > 0.02 else 0,
        "ml_label_10pct": 1 if pos.peak >= pos.entry_price * 1.10 else 0,
        "ml_label_20pct": 1 if pos.peak >= pos.entry_price * 1.20 else 0,
    }
    write_master_header = not MASTER_CSV.exists()
    try:
        with open(MASTER_CSV, "a", newline="\n", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MASTER_FIELDNAMES, extrasaction="ignore",
                                    lineterminator="\n")
            if write_master_header:
                writer.writeheader()
            writer.writerow(master_row)
        log.info(f"  -> appended to master_trades.csv ({MASTER_CSV})")
    except Exception as e:
        log.error(f"Failed to append to master_trades.csv: {e}")

    log.info(f"TRADE CLOSED: {pos.symbol} {exit_reason} "
             f"PnL={pnl_pct*100:+.2f}% (${pnl_dollar:+.2f}) "
             f"hold={hold_min:.1f}min")


# ═══════════════════════════════════════════════════════════════════════════════
# WATCHLIST MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def update_watchlist(candidates: List[dict]):
    """Add candidates to watchlist, expire old entries, subscribe WS ticks."""
    now    = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=WATCHLIST_TTL_MIN)

    new_syms = []
    for c in candidates:
        symbol = c["symbol"]
        if symbol not in watchlist and symbol not in positions:
            watchlist[symbol] = {
                "added":        now,
                "price":        c["price"],
                "intraday_pct": c["intraday_pct"],
                "gap_up_pct":   c.get("gap_up_pct", 0.0),
                "rvol":         c.get("rvol", 0),
                "rsi":          c.get("rsi", 0),
                "today_vol":    c.get("today_vol", 0.0),
            }
            new_syms.append(symbol)
            gap_tag = f"  GAP+{c.get('gap_up_pct',0):.1f}%" if c.get("gap_up_pct", 0) >= MIN_GAP_UP_PCT > 0 else ""
            log.info(f"  + Watchlist <- {symbol:6s}  "
                     f"+{c['intraday_pct']:.1f}% intra  "
                     f"RVOL:{c.get('rvol',0):.1f}x  RSI:{c.get('rsi',0):.0f}{gap_tag}")

    # Subscribe new watchlist symbols to WS tick data
    if new_syms:
        ws_subscribe_symbols(new_syms, feed_type="trades")

    expired = [s for s, d in watchlist.items() if d["added"] < cutoff]
    for s in expired:
        log.info(f"  - Expired from watchlist: {s}")
        del watchlist[s]
        ws_unsubscribe_symbols([s], feed_type="trades")


# ═══════════════════════════════════════════════════════════════════════════════
# SELL EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

def _execute_sell(symbol: str, exit_price: float, reason: str, dry_run: bool = False):
    """Execute a sell for a tracked position."""
    if symbol not in positions:
        return
    if symbol in currently_selling:
        return

    pos = positions[symbol]
    currently_selling.add(symbol)

    order_id = place_market_order(symbol, pos.shares, OrderSide.SELL, dry_run=dry_run)
    if order_id:
        ep = exit_price * (1 - SLIPPAGE_PCT)
        pnl_pct = (ep - pos.entry_price) / pos.entry_price
        log.info(f"  SELL {symbol}  {pnl_pct*100:+.1f}%  [{reason}]  "
                 f"entry=${pos.entry_price:.2f} exit=${ep:.2f} peak=${pos.peak:.2f}")
        log_trade(pos, ep, reason)

        pnl_dollar = pnl_pct * pos.position_value
        if pnl_dollar < 0:
            daily_losses[symbol] = daily_losses.get(symbol, 0) + abs(pnl_dollar)

        del positions[symbol]
        sell_cooldown[symbol] = datetime.now(timezone.utc)
        watchlist.pop(symbol, None)
        currently_selling.discard(symbol)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_symbol(symbol: str, rvol: float, gap_pct: float,
                    equity: float, dry_run: bool) -> Optional[Position]:
    """Full entry evaluation for one symbol. Returns Position if entry taken."""

    # Get tick candles (prefer live WS buffer, fallback to REST)
    tick_candles = get_intraday_bars(symbol)
    if tick_candles is None or tick_candles.empty or len(tick_candles) < 20:
        n_bars = 0 if tick_candles is None or (hasattr(tick_candles, 'empty') and tick_candles.empty) else len(tick_candles)
        log.info(f"  {symbol}: skip -- tick bars={n_bars} < 20")
        return None

    bars5m = get_fivemin_bars(symbol)
    bars1m = fetch_bars(symbol, "1min")

    session_open = float(tick_candles["open"].iloc[0])
    prev_close = fetch_prev_close(symbol) or session_open
    gap_up_pct = (session_open - prev_close) / prev_close * 100 if prev_close > 0 else 0.0

    current = float(tick_candles["close"].iloc[-1])
    id_pct = (current - session_open) / session_open * 100 if session_open > 0 else 0.0

    # Pre-score fast filters
    if id_pct < MIN_INTRADAY_PCT:
        log.info(f"  {symbol}: skip -- intraday {id_pct:.1f}% < {MIN_INTRADAY_PCT}%")
        return None

    svol = float(tick_candles["volume"].sum())
    elapsed_min = (tick_candles.index[-1] - tick_candles.index[0]).total_seconds() / 60 + 1
    dv = current * svol * (5 / max(elapsed_min, 1))
    if dv < MIN_DOLLAR_VOL_5MIN:
        log.info(f"  {symbol}: skip -- dvol_5m ${dv:,.0f} < ${MIN_DOLLAR_VOL_5MIN:,.0f}")
        return None

    if len(tick_candles) < RSI_PERIOD + 1:
        log.info(f"  {symbol}: skip -- bars {len(tick_candles)} < {RSI_PERIOD+1} for RSI")
        return None

    rsi = calc_rsi(tick_candles["close"])
    if rsi > MAX_RSI_ENTRY or rsi < MIN_RSI_ENTRY:
        log.info(f"  {symbol}: skip -- RSI {rsi:.1f} outside [{MIN_RSI_ENTRY}-{MAX_RSI_ENTRY}]")
        return None

    # Velocity pre-checks
    if len(tick_candles) >= VELOCITY_CONFIRM_BARS + 1:
        if current <= float(tick_candles["close"].iloc[-(VELOCITY_CONFIRM_BARS + 1)]):
            log.info(f"  {symbol}: skip -- price not confirming over last {VELOCITY_CONFIRM_BARS} bars")
            return None
    if len(tick_candles) >= VELOCITY_BARS * 2:
        vel_check, _ = calc_velocity(tick_candles["close"])
        if vel_check < 0 or vel_check > MAX_VELOCITY_PCT:
            log.info(f"  {symbol}: skip -- velocity {vel_check:.1f}% (max {MAX_VELOCITY_PCT}%)")
            return None

    # Full scoring
    (bull_score, bull_fired, mfp, gate_passed, eff_thr,
     fm_score, fm_fired, vel_pct, ctx_delta, ctx_notes,
     atr_blocked, smf, fm_gate) = score_bull_signals(
        tick_candles, bars5m, gap_up_pct, session_open, id_pct, rvol=rvol)

    # Required signal gate
    has_required = any(s in bull_fired for s in {"VolSurge", "5Min3WhiteSoldiers", "5MinHigherHighs", "BullEngulf"})
    if not has_required:
        log.info(f"  {symbol}: skip -- no required signal (fired: {bull_fired})")
        return None

    # WF rec #1: fm_score gate at 7.5
    if fm_score < FIVEMIN_SCORE_MIN_ENTRY:
        log.info(f"  {symbol}: skip -- fm_score {fm_score:.1f} < {FIVEMIN_SCORE_MIN_ENTRY}")
        return None

    # WF rec #4: conditional bull_score floor
    effective_min_bs = 10.0 if fm_score < 9.0 else WEIGHTED_THRESHOLD
    if bull_score < effective_min_bs:
        log.info(f"  {symbol}: skip -- bull_score {bull_score:.1f} < {effective_min_bs:.1f} "
                 f"(fm={fm_score:.1f} fired={bull_fired})")
        return None

    if bull_score < eff_thr or not gate_passed:
        log.info(f"  {symbol}: skip -- score {bull_score:.1f} < thr {eff_thr:.1f} "
                 f"or gate_passed={gate_passed} (fm={fm_score:.1f})")
        return None

    # ML gate
    sig_for_ml = {f"sig_{s}": 1 if s in bull_fired else 0 for s in ALL_SIGNAL_NAMES}
    bb_cnt = sum(1 for s in {"VolSurge", "5Min3WhiteSoldiers", "5MinHigherHighs", "BullEngulf"} if s in bull_fired)

    feats = {
        "rvol": rvol, "intraday_pct": id_pct, "gap_up_pct": gap_up_pct,
        "velocity_pct": vel_pct, "move_freshness_pct": mfp or 0.0,
        "rsi": rsi, "fivemin_score": fm_score,
        "tick_bars": len(tick_candles), "dvol_5m_est": dv,
        "big_boy_count": bb_cnt,
        "atr_extension": ctx_delta if "ATRExtension" in ctx_notes else 0.0,
        "ctx_delta": ctx_delta, "bull_score": bull_score,
        "intraday_pct_at_entry": id_pct,
        "pm_high_pct": gap_up_pct,
        "gap_retention": id_pct / max(gap_up_pct, 1.0),
        "entry_hour_utc": datetime.now(timezone.utc).hour,
    }

    ml_p = _ml_prob(feats, sig_for_ml)
    if ml_p < ML_GATE_THRESHOLD:
        log.info(f"{symbol}: ML gate block (p={ml_p:.2f} < {ML_GATE_THRESHOLD})")
        return None

    # Position sizing
    ep = current * (1 + SLIPPAGE_PCT)
    sr = max(1, int((equity * RISK_PER_TRADE_PCT) / (ep * TRAIL_PCT)))
    sp2 = int(equity * POSITION_FRAC / ep)
    sh = max(1, min(sr, sp2))

    # Compute ATR for WF rec #2
    entry_atr = float(calc_atr(tick_candles).iloc[-1]) if len(tick_candles) >= ATR_PERIOD else 0.0

    log.info(f"  BUY SIGNAL: {symbol} score={bull_score:.1f}/{eff_thr:.1f} "
             f"fm={fm_score:.1f} rvol={rvol:.0f}x id={id_pct:.1f}% "
             f"rsi={rsi:.0f} shares={sh} fired={bull_fired}")

    # Place order
    order_id = place_market_order(symbol, sh, OrderSide.BUY, dry_run=dry_run)
    if order_id is None:
        return None

    pos = Position(
        symbol=symbol, entry_price=ep, shares=sh,
        bull_score=bull_score, bull_fired=bull_fired,
        rvol=rvol, intraday_pct=id_pct, entry_atr=entry_atr,
        ml_features=feats,
    )
    pos.alpaca_order_id = order_id
    return pos


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRADING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def run_bot(capital: float, max_pos: int, dry_run: bool, scan_interval: int):
    """Main bot loop with snapshot scanning, WS tick candles, and watchlist."""
    global positions, daily_trades, daily_losses

    log.info("=" * 60)
    log.info("  SHITPOST TRADE BOT -- LIVE / PAPER")
    log.info("=" * 60)
    log.info(f"  Max positions: {max_pos}")
    log.info(f"  Dry run:       {dry_run}")
    log.info(f"  ML gate:       {'ENABLED' if ML_GATE_ENABLED else 'DISABLED'}")
    log.info(f"  Scan interval: {scan_interval}s (snapshot-based)")
    log.info(f"  fm_score gate: {FIVEMIN_SCORE_MIN_ENTRY}")
    log.info(f"  Runner RVOL:   {RUNNER_RVOL_THRESHOLD}")
    log.info(f"  WS ticks:      {'ENABLED' if USE_WEBSOCKETS else 'DISABLED'}")
    log.info(f"  Exits:         trail {TRAIL_PCT*100:.0f}%/{STAGE_1_TRAIL_PCT*100:.0f}%/"
             f"{STAGE_2_TRAIL_PCT*100:.0f}%/{STAGE_3_TRAIL_PCT*100:.0f}%  "
             f"hard stop {HARD_STOP_PCT*100:.0f}%  max hold {MAX_HOLD_MIN}min")
    log.info(f"  RVOL proj:     time-adjusted (factor={_session_volume_factor():.1f}x at startup)")
    log.info("=" * 60)

    cleanup_old_websockets()

    if ML_GATE_ENABLED:
        _load_ml()

    positions    = {}
    daily_trades = {}
    daily_losses = {}

    # Graceful shutdown
    running = True
    def _shutdown(sig, frame):
        nonlocal running
        log.info("Shutting down...")
        running = False
        exit_flag.set()
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Start WebSocket streams
    start_websocket_streams()

    # Load universe
    universe = get_tradable_symbols()
    universe_time = time.time()

    last_scan     = 0.0
    last_wl_check = 0.0
    _logged_waiting = False          # avoid spamming "waiting" every 60s

    while running and not exit_flag.is_set():
        now = datetime.now(timezone.utc)
        loop_start = time.time()

        # Weekend check — US markets closed Sat/Sun.
        # Use EDT date (UTC-4) so late-Friday-UTC still counts as Friday.
        edt_now = now - timedelta(hours=4)
        if edt_now.weekday() >= 5:  # 5=Saturday, 6=Sunday
            if not _logged_waiting:
                # Days until Monday
                days_until_mon = 7 - edt_now.weekday()  # Sat→2, Sun→1
                next_monday = (edt_now + timedelta(days=days_until_mon)).replace(
                    hour=4, minute=0, second=0, microsecond=0)
                wait_td = next_monday - edt_now
                hrs, rem = divmod(int(wait_td.total_seconds()), 3600)
                mins = rem // 60
                log.info(f"Weekend (market closed). "
                         f"Next pre-market opens Monday ~{hrs}h {mins}m from now.")
                _logged_waiting = True
            interruptible_sleep(300)  # check every 5 min on weekends
            continue

        # Market hours check — Alpaca extended hours: 4:00 AM – 8:00 PM EDT
        # EDT = UTC-4  →  08:00 UTC – 00:00 UTC (midnight)
        # So outside hours = 00:00–07:59 UTC
        if now.hour < 8:
            if not _logged_waiting:
                # Calculate next pre-market open (08:00 UTC = 4:00 AM EDT)
                next_open = now.replace(hour=8, minute=0, second=0, microsecond=0)
                if next_open <= now:
                    next_open += timedelta(days=1)
                wait_td = next_open - now
                hrs, rem = divmod(int(wait_td.total_seconds()), 3600)
                mins = rem // 60
                log.info(f"Outside market hours (pre-market opens 4:00 AM EDT / 08:00 UTC). "
                         f"Waiting ~{hrs}h {mins}m until next session...")
                _logged_waiting = True
            interruptible_sleep(60)
            continue
        _logged_waiting = False       # reset once inside market hours

        equity = get_account_equity() or capital

        # Print status
        log.info(f"[{now.strftime('%H:%M:%S')} UTC] Equity: ${equity:,.2f} | "
                 f"Positions: {len(positions)} | Watchlist: {len(watchlist)}")

        # ── Monitor open positions (full check) ──────────────────────────────
        for sym in list(positions.keys()):
            if exit_flag.is_set():
                break
            pos = positions[sym]
            try:
                # Get current price (WS preferred, else REST)
                if sym in live_prices:
                    current = live_prices[sym]
                else:
                    alpaca_pos = get_current_positions()
                    if sym in alpaca_pos:
                        current = alpaca_pos[sym]["current_price"]
                    else:
                        continue

                # Get bar data for soft exit checks
                tick_df = get_intraday_bars(sym)
                bars5m  = get_fivemin_bars(sym)
                bars1m  = fetch_bars(sym, "1min")

                exit_reason = pos.check_exit(current, tick_df=tick_df, bars5m=bars5m, bars1m=bars1m)
                if exit_reason:
                    _execute_sell(sym, current, exit_reason, dry_run=dry_run)
            except Exception as e:
                log.error(f"Error monitoring {sym}: {e}")

        if positions:
            for sym, pos in positions.items():
                cp = live_prices.get(sym, pos.peak)
                gp = (cp - pos.entry_price) / pos.entry_price * 100
                hm = (datetime.now(timezone.utc) - pos.entry_time).total_seconds() / 60
                log.info(f"  HOLD {sym}  ${cp:.2f}  {gp:+.1f}%  peak=${pos.peak:.2f}  {hm:.0f}m")

        # ── Flush stale tick candles ──────────────────────────────────────────
        flush_stale_tick_candles()

        # ── Refresh universe every hour ───────────────────────────────────────
        if time.time() - universe_time > 3600:
            _us_universe_cache.clear()
            universe = get_tradable_symbols()
            universe_time = time.time()

        # ── Stage 1: Snapshot scan ────────────────────────────────────────────
        if time.time() - last_scan >= scan_interval and universe:
            last_scan = time.time()
            candidates = run_snapshot_scan(universe)
            if candidates:
                update_watchlist(candidates)
            else:
                log.info(f"  No movers found -- next scan in {scan_interval}s")

        # ── Stage 2: Watchlist signal check -> entry ──────────────────────────
        if watchlist and time.time() - last_wl_check >= WATCHLIST_CHECK_SEC:
            last_wl_check = time.time()

            if len(positions) >= max_pos:
                log.info(f"  Max positions ({max_pos}) reached -- skipping entry check")
            else:
                slots = max_pos - len(positions)
                log.info(f"  Checking {len(watchlist)} watchlist symbol(s) ({slots} slot(s) open)")

                for sym in list(watchlist.keys()):
                    if exit_flag.is_set():
                        break
                    if len(positions) >= max_pos:
                        break
                    if sym in positions:
                        continue
                    if daily_trades.get(sym, 0) >= MAX_TRADES_PER_SYMBOL_DAY:
                        continue
                    if daily_losses.get(sym, 0) >= equity * MAX_LOSS_PER_SYMBOL_DAY_PCT:
                        continue
                    # Cooldown after recent sell
                    if sym in sell_cooldown:
                        elapsed = (datetime.now(timezone.utc) - sell_cooldown[sym]).total_seconds() / 60
                        if elapsed < COOLDOWN_AFTER_EXIT_MIN:
                            continue

                    wl_entry = watchlist[sym]
                    rvol     = wl_entry.get("rvol", 0)
                    gap_pct  = wl_entry.get("gap_up_pct", 0)

                    try:
                        pos = evaluate_symbol(sym, rvol, gap_pct, equity, dry_run)
                        if pos:
                            positions[sym] = pos
                            daily_trades[sym] = daily_trades.get(sym, 0) + 1
                            watchlist.pop(sym, None)

                            # Subscribe to tick data for the new position
                            ws_subscribe_symbols([sym], feed_type="trades")

                            log.info(f"  Position opened: {sym} @ ${pos.entry_price:.4f} "
                                     f"x{pos.shares} = ${pos.position_value:.2f}")
                    except Exception as e:
                        log.error(f"Error evaluating {sym}: {e}")

        # ── Pace the loop ─────────────────────────────────────────────────────
        elapsed = time.time() - loop_start
        sleep_time = max(1, WATCHLIST_CHECK_SEC - elapsed)
        interruptible_sleep(sleep_time)

    # ── Shutdown: close all positions ─────────────────────────────────────────
    log.info("Closing all positions on shutdown...")
    for sym, pos in list(positions.items()):
        try:
            cp = live_prices.get(sym, pos.peak)
            _execute_sell(sym, cp, "shutdown", dry_run=dry_run)
        except Exception as e:
            log.error(f"Failed to close {sym}: {e}")

    # Stop WS streams
    if _stock_stream:
        try:
            _stock_stream.stop()
        except Exception:
            pass
    if _trading_stream:
        try:
            _trading_stream.stop()
        except Exception:
            pass

    log.info("Bot stopped.")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Shitpost Trade Bot -- Live/Paper Trading")
    ap.add_argument("--capital", type=float, default=50_000,
                    help="Starting capital (default: 50000)")
    ap.add_argument("--max-positions", type=int, default=MAX_POSITIONS,
                    help=f"Max simultaneous positions (default: {MAX_POSITIONS})")
    ap.add_argument("--dry-run", action="store_true",
                    help="Log signals but don't place real orders")
    ap.add_argument("--scan-interval", type=int, default=SCAN_INTERVAL_SEC,
                    help=f"Seconds between snapshot scans (default: {SCAN_INTERVAL_SEC})")
    ap.add_argument("--enable-ml", action="store_true",
                    help="Enable ML gate (only after 500+ trades)")
    args = ap.parse_args()

    global ML_GATE_ENABLED
    if args.enable_ml:
        ML_GATE_ENABLED = True

    run_bot(
        capital=args.capital,
        max_pos=args.max_positions,
        dry_run=args.dry_run,
        scan_interval=args.scan_interval,
    )


if __name__ == "__main__":
    main()

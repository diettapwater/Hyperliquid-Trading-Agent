"""
hyperliquid_agent.py — Futures trading agent on Hyperliquid.

Paper mode: real market prices + indicators, trades simulated in hyperliquid_portfolio.json.
Live mode: real futures positions on Hyperliquid (up to 50x leverage, decentralized, US-accessible).

Same 4-concept structure as other agents:
  1. Tool schemas  — what the model can do
  2. Tool implementations — market data + portfolio / Hyperliquid integration
  3. execute_tool_call — glue between model and Python
  4. Agent loop — model decides what positions to open/close

.env keys needed:
  TRADER_MODE          — paper (default) or live
  HYPERLIQUID_API_KEY       — from Hyperliquid account (live only)
  HYPERLIQUID_API_SECRET    — from Hyperliquid account (live only)
  COINGECKO_API_KEY    — free demo key from coingecko.com/en/api
  LOREMASTER_BACKEND   — defaults to groq, but supports google/openrouter
  LOREMASTER_MODEL     — model override (optional)

Run:
  python hyperliquid_agent.py             # single analysis cycle
  python hyperliquid_agent.py --loop      # runs every N minutes
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

# Kronos forecast (optional — only active if repo is cloned)
_KRONOS_REPO = Path(__file__).parent / "kronos_proto" / "repo"
_kronos_available = _KRONOS_REPO.exists()
if _kronos_available:
    sys.path.insert(0, str(_KRONOS_REPO))
    try:
        import pandas as pd
        from model import Kronos, KronosTokenizer, KronosPredictor
        _kronos_tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        _kronos_model     = Kronos.from_pretrained("NeoQuasar/Kronos-small")
        _kronos_predictor = KronosPredictor(_kronos_model, _kronos_tokenizer, max_context=512)
        print("[Hyperliquid] Kronos model loaded.", flush=True)
    except Exception as _ke:
        _kronos_available = False
        print(f"[Hyperliquid] Kronos unavailable: {_ke}", flush=True)

from openai import OpenAI

# Hyperliquid SDK (live mode only)
_hl_info     = None
_hl_exchange = None
_hl_wallet_address: str = ""

HL_MAINNET_URL = "https://api.hyperliquid.xyz"


# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------

def _load_dotenv() -> None:
    for candidate in [Path(".env"), Path("env/.env"),
                      Path(__file__).parent / ".env",
                      Path(__file__).parent / "env/.env",
                      Path(__file__).parent.parent / "env/.env"]:
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:]
                    if "=" in line:
                        key, _, val = line.partition("=")
                        os.environ.setdefault(key.strip(), val.strip())
            break

_load_dotenv()


def _setup_hl_live() -> None:
    """Initialize Hyperliquid SDK clients for live mode."""
    global _hl_info, _hl_exchange, _hl_wallet_address
    try:
        from hyperliquid.info import Info
        from hyperliquid.exchange import Exchange
        from eth_account import Account

        raw_key = os.getenv("HYPERLIQUID_API_SECRET", "")
        if not raw_key:
            raise RuntimeError("HYPERLIQUID_API_SECRET not set in .env")
        private_key = raw_key if raw_key.startswith("0x") else ("0x" + raw_key)

        wallet = Account.from_key(private_key)

        # If HYPERLIQUID_API_KEY is set and differs from the derived address,
        # it's the main wallet address and the secret is an agent/API key.
        main_wallet = os.getenv("HYPERLIQUID_API_KEY", "").strip()
        if main_wallet and main_wallet.lower() != wallet.address.lower():
            _hl_wallet_address = main_wallet
            print(f"[Hyperliquid] Agent key mode — main wallet: {main_wallet}", flush=True)
            print(f"[Hyperliquid] Agent key address: {wallet.address}", flush=True)
        else:
            _hl_wallet_address = wallet.address
            print(f"[Hyperliquid] Wallet: {_hl_wallet_address}", flush=True)

        _hl_info     = Info(HL_MAINNET_URL, skip_ws=True)
        _hl_exchange = Exchange(wallet, HL_MAINNET_URL, account_address=_hl_wallet_address)
    except Exception as e:
        print(f"[Hyperliquid] WARNING: Live mode setup failed: {e}", flush=True)


# ---------------------------------------------------------------------------
# LLM client — same backend pattern
# ---------------------------------------------------------------------------

_BACKENDS = {
    "groq":       ("GROQ_API_KEY",       "https://api.groq.com/openai/v1",                          "llama-3.3-70b-versatile"),
    "openrouter": ("OPENROUTER_API_KEY",  "https://openrouter.ai/api/v1",                            "openai/gpt-4o"),
    "google":     ("GOOGLE_API_KEY",      "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3-flash-preview"),
    "nanogpt":    ("NANOGPT_API_KEY",     "https://nano-gpt.com/api/v1",                             "deepseek/deepseek-v3.2"),
}

BACKEND = os.getenv("LOREMASTER_BACKEND", "groq").lower()
if BACKEND not in _BACKENDS:
    raise RuntimeError(f"Unsupported backend '{BACKEND}'. Choose: groq, openrouter, google, nanogpt")

_key_name, _base_url, _default_model = _BACKENDS[BACKEND]
_api_key = os.environ.get(_key_name)
if not _api_key:
    raise RuntimeError(f"Missing {_key_name} in environment.")

client = OpenAI(api_key=_api_key, base_url=_base_url, timeout=60.0)
MODEL = os.getenv("LOREMASTER_MODEL", _default_model)

LOOP_INTERVAL  = int(os.getenv("LEV_LOOP_MINUTES", "15"))
TRADER_MODE    = os.getenv("TRADER_MODE", "paper").lower()
PORTFOLIO_FILE = os.getenv("HYPERLIQUID_PORTFOLIO_FILE", "./hyperliquid_portfolio.json")
STARTING_USDC  = float(os.getenv("TRADER_STARTING_USDC", "180"))

if TRADER_MODE == "live":
    _setup_hl_live()


def _hl_order_status_error(result: dict) -> str | None:
    """Hyperliquid returns status 'ok' at top level even when an order row has an error."""
    statuses = (result.get("response") or {}).get("data", {}).get("statuses")
    if not statuses:
        return None
    for st in statuses:
        if isinstance(st, dict) and st.get("error"):
            return str(st["error"])
    return None


def _hl_perp_is_delisted(market: str) -> bool:
    if _hl_info is None:
        return False
    try:
        for u in _hl_info.meta().get("universe", []):
            if u.get("name") == market:
                return bool(u.get("isDelisted"))
    except Exception:
        pass
    return False


def _hl_mid_or_coingecko(market: str, cg_usd: float) -> float:
    """Prefer Hyperliquid mid for sizing so notional matches the book."""
    if _hl_exchange is None:
        return cg_usd
    try:
        mids = _hl_exchange.info.all_mids()
        coin = _hl_exchange.info.name_to_coin[market]
        hl_px = float(mids[coin])
        if hl_px > 0:
            return hl_px
    except Exception:
        pass
    return cg_usd


def _hl_round_sz(market: str, sz: float) -> float:
    """Round size to per-asset szDecimals (required by HL; see tick-and-lot-size docs)."""
    asset = _hl_exchange.info.name_to_asset(market)
    d = _hl_exchange.info.asset_to_sz_decimals[asset]
    return round(sz, d)


# ---------------------------------------------------------------------------
# Markets
# ---------------------------------------------------------------------------

# Hyperliquid perpetual futures markets
# Primary: BTC, ETH, SOL (highest liquidity, tightest spreads)
# Secondary: ARB, OP, AVAX, LINK, SUI (good liquidity, more volatile)
# Meme/political: TRUMP, SPX, GRIFFAIN (high volatility, trend-follow only)
# Opportunistic: AAVE, CRV, UNI, (trade only with clear setups)
# REMOVED: XPL (manipulation target), low-vol DeFi tokens (REN, KNC, ZRX, BAT, SUSHI, BAL, COMP, YFI, MKR)
PERP_MARKETS = {
    "BTC", "ETH", "SOL", "ARB", "OP", "MATIC", "AVAX", "LINK",
    "UNI", "AAVE", "CRV",
    "SUI", "TRUMP", "SPX", "GRIFFAIN",
}

_COINGECKO_IDS = {
    "BTC":     "bitcoin",
    "ETH":     "ethereum",
    "SOL":     "solana",
    "ARB":     "arbitrum",
    "OP":      "optimism",
    "MATIC":   "matic-network",
    "AVAX":    "avalanche-2",
    "LINK":    "chainlink",
    "UNI":     "uniswap",
    "AAVE":    "aave",
    "CRV":     "curve-dao-token",
}

_price_cache:      dict  = {}
_price_cache_time: float = 0
PRICE_CACHE_TTL = 60

_indicator_cache:      dict = {}
_indicator_cache_time: dict = {}
INDICATOR_CACHE_TTL = 300

import urllib.request as _urllib

_CG_API_KEY = os.getenv("COINGECKO_API_KEY", "")


def _cg_get(url: str):
    headers = {"User-Agent": "hyperliquid-agent/1.0"}
    if _CG_API_KEY:
        headers["x-cg-demo-api-key"] = _CG_API_KEY
    req = _urllib.Request(url, headers=headers)
    with _urllib.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def _fetch_cg_prices() -> dict:
    global _price_cache, _price_cache_time
    if _price_cache and time.time() - _price_cache_time < PRICE_CACHE_TTL:
        return _price_cache
    ids  = ",".join(_COINGECKO_IDS.values())
    url  = f"https://api.coingecko.com/api/v3/simple/price?ids={ids}&vs_currencies=usd&include_24hr_change=true"
    raw  = _cg_get(url)
    result = {}
    for symbol, cg_id in _COINGECKO_IDS.items():
        if cg_id in raw:
            result[symbol] = {
                "usd":            raw[cg_id].get("usd", 0),
                "usd_24h_change": raw[cg_id].get("usd_24h_change") or 0,
            }
    _price_cache      = result
    _price_cache_time = time.time()
    return result


def _hl_post(payload: dict) -> any:
    """POST to Hyperliquid info API (works in both paper and live mode)."""
    data = json.dumps(payload).encode()
    req = _urllib.Request(
        HL_MAINNET_URL + "/info",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with _urllib.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def _fetch_klines(symbol: str, interval: str = "1h", hours: int = 72) -> list:
    """Fetch real OHLCV candles from Hyperliquid. Returns (open,high,low,close,volume) oldest-first."""
    key = f"klines_{symbol}_{interval}"
    if key in _indicator_cache and time.time() - _indicator_cache_time.get(key, 0) < INDICATOR_CACHE_TTL:
        return _indicator_cache[key]
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - (hours * 3600 * 1000)
    try:
        raw = _hl_post({
            "type": "candleSnapshot",
            "req": {"coin": symbol, "interval": interval, "startTime": start_ms, "endTime": now_ms},
        })
        klines = [
            (float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c.get("v", 0)))
            for c in raw
        ]
    except Exception as e:
        print(f"[Hyperliquid] HL candle fetch failed for {symbol}, falling back to CoinGecko: {e}", flush=True)
        cg_id = _COINGECKO_IDS.get(symbol)
        if not cg_id:
            return []
        url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart?vs_currency=usd&days=3"
        data = _cg_get(url)
        prices = [p[1] for p in data.get("prices", [])]
        klines = [(p, p, p, p, 0) for p in prices]
    _indicator_cache[key] = klines
    _indicator_cache_time[key] = time.time()
    return klines


def _fetch_close_prices(symbol: str) -> list:
    return [k[3] for k in _fetch_klines(symbol)]


def _fetch_ohlc(symbol: str) -> list:
    """Return (open, high, low, close) tuples for backward compat with indicator math."""
    return [(o, h, l, c) for o, h, l, c, *_ in _fetch_klines(symbol)]


def _fetch_volumes(symbol: str) -> list:
    """Return volume series from candles."""
    return [k[4] if len(k) > 4 else 0 for k in _fetch_klines(symbol)]


# Indicator math (identical to Kraken agent)
def _ema_series(prices, period):
    if len(prices) < period:
        return []
    k = 2.0 / (period + 1)
    result = [sum(prices[:period]) / period]
    for p in prices[period:]:
        result.append(p * k + result[-1] * (1 - k))
    return result

def _calc_sma(prices, period=20):
    return sum(prices[-period:]) / period if len(prices) >= period else None

def _calc_rsi(prices, period=14):
    if len(prices) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(prices)):
        d = prices[i] - prices[i-1]
        gains.append(max(d, 0.0)); losses.append(max(-d, 0.0))
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        ag = (ag * (period-1) + gains[i]) / period
        al = (al * (period-1) + losses[i]) / period
    return 100.0 if al == 0 else 100.0 - (100.0 / (1 + ag / al))

def _calc_macd(prices):
    if len(prices) < 35:
        return None, None, None
    e12 = _ema_series(prices, 12)
    e26 = _ema_series(prices, 26)
    ml  = [a - b for a, b in zip(e12[len(e12)-len(e26):], e26)]
    if len(ml) < 9:
        return None, None, None
    sig = _ema_series(ml, 9)
    return ml[-1], sig[-1], ml[-1] - sig[-1]

def _calc_cci(ohlc, period=20):
    if len(ohlc) < period:
        return None
    tp     = [(h + l + c) / 3 for _, h, l, c in ohlc[-period:]]
    sma_tp = sum(tp) / period
    md     = sum(abs(t - sma_tp) for t in tp) / period
    return 0.0 if md == 0 else (tp[-1] - sma_tp) / (0.015 * md)

def _calc_atr(ohlc, period=14):
    if len(ohlc) < period + 1:
        return None
    trs = [max(h-l, abs(h-ohlc[i-1][3]), abs(l-ohlc[i-1][3]))
           for i, (_, h, l, _c) in enumerate(ohlc) if i > 0]
    if len(trs) < period:
        return None
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period-1) + tr) / period
    return atr

def _calc_vwap(klines_with_vol):
    """Calculate VWAP from (open, high, low, close, volume) candles. Uses last 24 candles (24h for 1h candles)."""
    recent = klines_with_vol[-24:] if len(klines_with_vol) >= 24 else klines_with_vol
    cum_tpv = 0.0
    cum_vol = 0.0
    for o, h, l, c, v in recent:
        tp = (h + l + c) / 3.0
        cum_tpv += tp * v
        cum_vol += v
    return cum_tpv / cum_vol if cum_vol > 0 else None


# ---------------------------------------------------------------------------
# Hyperliquid market data (funding, OI, prices from HL directly)
# ---------------------------------------------------------------------------

_hl_meta_cache: dict = {}
_hl_meta_cache_time: float = 0
HL_META_CACHE_TTL = 30  # refresh every 30s — this is live trading data


def _fetch_hl_meta_and_ctxs() -> tuple:
    """Fetch metaAndAssetCtxs — returns (universe_list, asset_ctx_list)."""
    global _hl_meta_cache, _hl_meta_cache_time
    if _hl_meta_cache and time.time() - _hl_meta_cache_time < HL_META_CACHE_TTL:
        return _hl_meta_cache["universe"], _hl_meta_cache["ctxs"]
    raw = _hl_post({"type": "metaAndAssetCtxs"})
    universe = raw[0]["universe"]  # list of {name, szDecimals, maxLeverage, ...}
    ctxs = raw[1]                  # list of {funding, openInterest, markPx, midPx, ...}
    _hl_meta_cache = {"universe": universe, "ctxs": ctxs}
    _hl_meta_cache_time = time.time()
    return universe, ctxs


def _get_asset_ctx(symbol: str) -> dict | None:
    """Get the asset context for a specific symbol from HL."""
    universe, ctxs = _fetch_hl_meta_and_ctxs()
    for i, u in enumerate(universe):
        if u.get("name") == symbol and i < len(ctxs):
            return ctxs[i]
    return None


def get_funding_and_oi() -> str:
    """Tool: Get funding rates, open interest, and mark prices from Hyperliquid directly."""
    try:
        universe, ctxs = _fetch_hl_meta_and_ctxs()
        lines = [
            "Hyperliquid Funding Rates & Open Interest:",
            "─────────────────────────────────────────",
            f"{'MARKET':<10} {'FUNDING/8h':>12} {'FUNDING APR':>12} {'OI ($)':>14} {'MARK PX':>14} {'24h VOL ($)':>14}",
        ]
        for i, u in enumerate(universe):
            name = u.get("name", "")
            if name not in PERP_MARKETS or i >= len(ctxs):
                continue
            ctx = ctxs[i]
            funding_1h = float(ctx.get("funding", 0))
            funding_8h = funding_1h * 8   # HL reports hourly, normalize to 8h
            funding_apr = funding_1h * 8760  # annualized
            oi_raw = float(ctx.get("openInterest", 0))
            mark = float(ctx.get("markPx", 0))
            oi_usd = oi_raw * mark
            vol = float(ctx.get("dayNtlVlm", 0))
            lines.append(
                f"{name:<10} {funding_8h:>+12.6f} {funding_apr:>+11.1f}% ${oi_usd:>13,.0f} ${mark:>13,.2f} ${vol:>13,.0f}"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"Error fetching HL funding/OI: {e}"


def get_oi_changes(symbol: str) -> str:
    """Tool: Compare current OI to recent candle volume to detect manipulation signals."""
    try:
        ctx = _get_asset_ctx(symbol)
        if not ctx:
            return f"No data for {symbol}"
        oi_raw = float(ctx.get("openInterest", 0))
        mark = float(ctx.get("markPx", 0))
        oi_usd = oi_raw * mark
        vol_24h = float(ctx.get("dayNtlVlm", 0))
        prev_px = float(ctx.get("prevDayPx", 0))
        premium = float(ctx.get("premium", 0))

        # Ratio check: high OI relative to volume = potential manipulation
        oi_vol_ratio = oi_usd / vol_24h if vol_24h > 0 else float("inf")

        warning = ""
        if oi_vol_ratio > 5:
            warning = " ⚠️ HIGH OI/VOLUME RATIO — possible manipulation or illiquid market"
        elif oi_vol_ratio > 2:
            warning = " ⚡ Elevated OI relative to volume — trade with caution"

        return (
            f"OI Analysis for {symbol}:\n"
            f"  Open Interest:   ${oi_usd:,.0f} ({oi_raw:.4f} contracts)\n"
            f"  24h Volume:      ${vol_24h:,.0f}\n"
            f"  OI/Volume Ratio: {oi_vol_ratio:.2f}{warning}\n"
            f"  Mark Price:      ${mark:,.2f}\n"
            f"  Prev Day Price:  ${prev_px:,.2f}\n"
            f"  Premium:         {premium:+.6f}"
        )
    except Exception as e:
        return f"Error analyzing OI for {symbol}: {e}"


# ---------------------------------------------------------------------------
# Portfolio helpers (paper mode)
# ---------------------------------------------------------------------------

def _load_portfolio() -> dict:
    path = Path(PORTFOLIO_FILE)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "usdc":      STARTING_USDC,
        "positions": [],
        "trades":    [],
        "created":   time.strftime("%Y-%m-%d %H:%M"),
    }

def _save_portfolio(p: dict) -> None:
    Path(PORTFOLIO_FILE).write_text(json.dumps(p, indent=2), encoding="utf-8")

def _liq_price(entry: float, leverage: float, direction: str) -> float:
    mm = 0.005  # 0.5% maintenance margin
    if direction == "long":
        return entry * (1 - 1 / leverage + mm)
    return entry * (1 + 1 / leverage - mm)

def _pos_pnl(pos: dict, price: float) -> float:
    size = pos["margin_usdc"] * pos["leverage"]
    if pos["direction"] == "long":
        return (price / pos["entry_price"] - 1) * size
    return (1 - price / pos["entry_price"]) * size

def _check_liquidations(portfolio: dict, prices: dict) -> list:
    msgs = []
    for pos in portfolio["positions"]:
        if pos["status"] != "open":
            continue
        price = prices.get(pos["market"], 0)
        liq   = pos["liquidation_price"]
        wiped = (pos["direction"] == "long" and price <= liq) or \
                (pos["direction"] == "short" and price >= liq)
        if wiped:
            pos["status"]       = "liquidated"
            pos["closed_at"]    = time.strftime("%Y-%m-%d %H:%M")
            pos["close_price"]  = price
            pos["realized_pnl"] = -pos["margin_usdc"]
            msgs.append(
                f"LIQUIDATED: {pos['direction'].upper()} {pos['market']} "
                f"x{pos['leverage']} — lost ${pos['margin_usdc']:.2f} margin"
            )
    return msgs


# ── Tool functions ────────────────────────────────────────────────────────

def get_hyperliquid_account() -> str:
    if TRADER_MODE == "paper":
        portfolio  = _load_portfolio()
        open_pos   = [p for p in portfolio["positions"] if p["status"] == "open"]
        try:
            prices = {s: d["usd"] for s, d in _fetch_cg_prices().items()}
        except Exception:
            prices = {}
        upnl = sum(_pos_pnl(p, prices.get(p["market"], p["entry_price"])) for p in open_pos)
        total_col = portfolio["usdc"] + upnl
        return (
            f"Hyperliquid Account [PAPER] — {time.strftime('%H:%M')}\n"
            "─────────────────────────────────────────\n"
            f"Balance:        ${portfolio['usdc']:.2f} USDC\n"
            f"Unrealized P&L: ${upnl:+.2f}\n"
            f"Collateral:     ${total_col:.2f}\n"
            f"Open positions: {len(open_pos)}\n"
            f"Total trades:   {len(portfolio['trades'])}"
        )
    else:
        assert _hl_info is not None, "Live mode not initialized"
        try:
            state   = _hl_info.user_state(_hl_wallet_address)
            # marginSummary = total account; crossMarginSummary = cross positions only
            summary = state.get("marginSummary", state.get("crossMarginSummary", {}))
            acct_val     = float(summary.get("accountValue",   0))
            margin_used  = float(summary.get("totalMarginUsed", 0))
            withdrawable = float(summary.get("withdrawable",   0))
            n_pos = len([p for p in state.get("assetPositions", [])
                         if float(p["position"]["szi"]) != 0])
            return (
                f"Hyperliquid Account [LIVE] — {time.strftime('%H:%M')}\n"
                "─────────────────────────────────────────\n"
                f"Account Value:  ${acct_val:.2f}\n"
                f"Margin Used:    ${margin_used:.2f}\n"
                f"Withdrawable:   ${withdrawable:.2f}\n"
                f"Open positions: {n_pos}\n"
                f"Wallet:         {_hl_wallet_address}"
            )
        except Exception as e:
            return f"Error fetching live account: {e}"

def get_hyperliquid_positions() -> str:
    if TRADER_MODE == "paper":
        portfolio  = _load_portfolio()
        open_pos   = [p for p in portfolio["positions"] if p["status"] == "open"]
        try:
            prices = {s: d["usd"] for s, d in _fetch_cg_prices().items()}
        except Exception:
            prices = {}
        if not open_pos:
            return "No open positions."
        lines = ["Open Positions:", "─────────────────────────────────────────"]
        for pos in open_pos:
            price  = prices.get(pos["market"], pos["entry_price"])
            pnl    = _pos_pnl(pos, price)
            pnl_pct = (pnl / pos["margin_usdc"] * 100) if pos["margin_usdc"] > 0 else 0
            liq    = pos["liquidation_price"]
            lines.append(
                f"{pos['direction'].upper()} {pos['market']} x{pos['leverage']} @ ${pos['entry_price']:.2f} "
                f"(now ${price:.2f}) | margin=${pos['margin_usdc']:.2f} | "
                f"P&L=${pnl:+.2f} ({pnl_pct:+.1f}%) | liq=${liq:.2f}"
            )
        return "\n".join(lines)
    else:
        assert _hl_info is not None, "Live mode not initialized"
        try:
            state    = _hl_info.user_state(_hl_wallet_address)
            pos_list = [p["position"] for p in state.get("assetPositions", [])
                        if float(p["position"]["szi"]) != 0]
            if not pos_list:
                return "No open positions."
            try:
                prices = {s: d["usd"] for s, d in _fetch_cg_prices().items()}
            except Exception:
                prices = {}
            lines = ["Open Positions [LIVE]:", "─────────────────────────────────────────"]
            for pos in pos_list:
                coin   = pos["coin"]
                szi    = float(pos["szi"])
                direction = "LONG" if szi > 0 else "SHORT"
                entry  = float(pos.get("entryPx") or 0)
                upnl   = float(pos.get("unrealizedPnl") or 0)
                liq    = pos.get("liquidationPx") or "N/A"
                lev    = pos.get("leverage", {}).get("value", "?")
                price  = prices.get(coin, entry)
                lines.append(
                    f"{direction} {coin} x{lev} @ ${entry:.2f} "
                    f"(now ${price:.2f}) | size={abs(szi):.4f} | "
                    f"uPnL=${upnl:+.2f} | liq=${liq}"
                )
            return "\n".join(lines)
        except Exception as e:
            return f"Error fetching live positions: {e}"

def get_market_prices() -> str:
    try:
        prices = _fetch_cg_prices()
        lines = []
        for symbol in sorted(PERP_MARKETS):
            if symbol in prices:
                p = prices[symbol]
                lines.append(f"{symbol:6s} ${p['usd']:>12,.2f}  ({p['usd_24h_change']:>+6.2f}%)")
        return "Market Prices:\n─────────────────────────────────────────\n" + "\n".join(lines)
    except Exception as e:
        return f"Error fetching prices: {e}"

def get_technical_indicators(symbol: str) -> str:
    try:
        klines_full = _fetch_klines(symbol)  # (o, h, l, c, v) tuples
        prices = [k[3] for k in klines_full]
        if not prices or len(prices) < 20:
            return f"Insufficient data for {symbol}"
        ohlc   = [(o, h, l, c) for o, h, l, c, *_ in klines_full]
        sma    = _calc_sma(prices)
        rsi    = _calc_rsi(prices)
        macd, signal, hist = _calc_macd(prices)
        cci    = _calc_cci(ohlc)
        atr    = _calc_atr(ohlc)
        vwap   = _calc_vwap(klines_full) if len(klines_full[0]) >= 5 else None

        # Volume analysis
        volumes = [k[4] if len(k) > 4 else 0 for k in klines_full]
        vol_avg_20 = sum(volumes[-20:]) / 20 if len(volumes) >= 20 else None
        vol_current = volumes[-1] if volumes else None
        vol_ratio = (vol_current / vol_avg_20) if (vol_avg_20 and vol_avg_20 > 0) else None

        # Funding + OI from HL
        ctx = _get_asset_ctx(symbol)
        funding_1h = float(ctx.get("funding", 0)) if ctx else None
        funding_8h = funding_1h * 8 if funding_1h is not None else None
        oi_raw = float(ctx.get("openInterest", 0)) if ctx else None
        mark_px = float(ctx.get("markPx", 0)) if ctx else None
        oi_usd = (oi_raw * mark_px) if (oi_raw and mark_px) else None

        lines = [
            f"Indicators for {symbol}:",
            "─────────────────────────────────────────",
            f"Price:           ${prices[-1]:>12,.2f}",
            f"SMA(20):         ${sma:>12,.2f}" if sma else "SMA(20):         N/A",
            f"VWAP(24h):       ${vwap:>12,.2f}" if vwap else "VWAP(24h):       N/A",
            f"Price vs VWAP:   {'ABOVE ✓' if (vwap and prices[-1] > vwap) else 'BELOW ✗'}" if vwap else "",
            f"RSI(14):         {rsi:>12.2f}" if rsi else "RSI(14):         N/A",
            f"MACD:            {macd:>12.4f}" if macd else "MACD:            N/A",
            f"Signal:          {signal:>12.4f}" if signal else "Signal:          N/A",
            f"Histogram:       {hist:>12.4f}" if hist else "Histogram:       N/A",
            f"CCI(20):         {cci:>12.2f}" if cci else "CCI(20):         N/A",
            f"ATR(14):         {atr:>12.2f}" if atr else "ATR(14):         N/A",
            "─── Funding & OI ───",
            f"Funding (8h):    {funding_8h:>+12.6f}" if funding_8h is not None else "Funding:         N/A",
            f"Funding signal:  {'LONGS PAY (crowded)' if (funding_8h and funding_8h > 0.0001) else 'SHORTS PAY (longs favored)' if (funding_8h and funding_8h < -0.00005) else 'NEUTRAL'}" if funding_8h is not None else "",
            f"Open Interest:   ${oi_usd:>12,.0f}" if oi_usd else "Open Interest:   N/A",
            "─── Volume ───",
            f"Current Vol:     {vol_current:>12,.2f}" if vol_current else "Current Vol:     N/A",
            f"Avg Vol (20):    {vol_avg_20:>12,.2f}" if vol_avg_20 else "Avg Vol (20):    N/A",
            f"Vol Ratio:       {vol_ratio:>12.2f}x {'⚡ HIGH' if (vol_ratio and vol_ratio > 1.5) else ''}" if vol_ratio else "Vol Ratio:       N/A",
        ]
        return "\n".join(l for l in lines if l)
    except Exception as e:
        return f"Error calculating indicators for {symbol}: {e}"

def get_kronos_forecast(symbol: str, bars: int = 5) -> str:
    """Run Kronos ML model to forecast next N candle closes for a symbol."""
    if not _kronos_available:
        return f"Kronos unavailable — clone trading/kronos_proto/repo to enable."
    try:
        klines = _fetch_klines(symbol)   # (o, h, l, c, v) tuples from existing cache
        if len(klines) < 50:
            return f"Insufficient data for Kronos forecast on {symbol}"

        df = pd.DataFrame(klines, columns=["open","high","low","close","volume"])
        df["timestamp"] = pd.date_range(end=pd.Timestamp.utcnow(), periods=len(df), freq="1h")
        df = df.assign(amount=df["close"] * df["volume"])

        x_df        = df[["open","high","low","close","volume","amount"]]
        x_timestamp = df["timestamp"]
        interval_td = pd.Timedelta(hours=1)
        last_ts     = df["timestamp"].iloc[-1]
        y_timestamp = pd.Series([last_ts + interval_td * (i + 1) for i in range(bars)])

        pred_df     = _kronos_predictor.predict(
            df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
            pred_len=bars, T=1.0, top_p=0.9, sample_count=1, verbose=False,
        )

        last_close  = df["close"].iloc[-1]
        pred_closes = pred_df["close"].values
        changes     = [(p - last_close) / last_close * 100 for p in pred_closes]
        net         = changes[-1]
        direction   = "UP" if net > 0 else "DOWN"
        confidence  = "HIGH" if abs(net) > 1.5 else "MODERATE" if abs(net) > 0.5 else "LOW"

        lines = [
            f"Kronos Forecast — {symbol} (next {bars}h):",
            f"  Last close : ${last_close:,.4f}",
            f"  Direction  : {direction}  ({confidence} confidence)",
            f"  Net change : {net:+.2f}%",
            "  Bar-by-bar :",
        ]
        for i, (p, c) in enumerate(zip(pred_closes, changes), 1):
            arrow = "▲" if c > 0 else "▼"
            lines.append(f"    h+{i}: ${p:,.4f}  ({arrow}{c:+.2f}%)")
        return "\n".join(lines)
    except Exception as e:
        return f"Kronos forecast error for {symbol}: {e}"


def open_position(market: str, direction: str, leverage: int, margin_usdc: float) -> str:
    """Open a long or short position."""
    if TRADER_MODE != "paper":
        assert _hl_exchange is not None, "Live mode not initialized"
        try:
            if _hl_perp_is_delisted(market):
                return f"Cannot open {direction} on {market}: delisted on Hyperliquid"
            prices = _fetch_cg_prices()
            cg     = float(prices.get(market, {}).get("usd") or 0)
            price  = _hl_mid_or_coingecko(market, cg)
            if price <= 0:
                return f"Cannot open {direction} on {market}: price unavailable"
            raw_sz = (margin_usdc * leverage) / price
            sz     = _hl_round_sz(market, raw_sz)
            if sz <= 0:
                return (
                    f"Cannot open {direction} on {market}: size rounds to zero "
                    f"(margin ${margin_usdc:.2f} x{leverage} too small for lot rules — try larger margin)"
                )
            is_buy  = (direction.lower() == "long")
            _hl_exchange.update_leverage(leverage, market, is_cross=True)
            result  = _hl_exchange.market_open(market, is_buy, sz, None, 0.01)
            print(f"[Hyperliquid] market_open raw response: {result}", flush=True)
            status  = result.get("status", "unknown")
            if status != "ok":
                return f"Order rejected — status={status}: {result}"
            row_err = _hl_order_status_error(result)
            if row_err:
                return f"Order rejected — {row_err} (size was {sz}, px≈${price:.2f}) | raw={result}"
            statuses = (result.get("response") or {}).get("data", {}).get("statuses") or []
            fill_px = price
            for st in statuses:
                if isinstance(st, dict) and st.get("filled"):
                    fi = st["filled"]
                    if fi.get("avgPx") is not None:
                        fill_px = float(fi["avgPx"])
                    break
            return (
                f"OPENED {direction.upper()} {market} x{leverage} @ ~${float(fill_px):.2f}\n"
                f"  Size: {sz} | Margin: ${margin_usdc:.2f}"
            )
        except Exception as e:
            return f"Error opening {direction} on {market}: {e}"
    
    try:
        portfolio = _load_portfolio()
        prices = _fetch_cg_prices()
        entry_price = prices.get(market, {}).get("usd", 0)
        
        if entry_price <= 0:
            return f"Cannot open {direction} on {market}: price unavailable"
        if margin_usdc > portfolio["usdc"]:
            return f"Cannot open {market}: insufficient margin (have ${portfolio['usdc']:.2f}, need ${margin_usdc:.2f})"
        
        liq = _liq_price(entry_price, leverage, direction)
        pos = {
            "market":            market,
            "direction":         direction.lower(),
            "leverage":          leverage,
            "entry_price":       entry_price,
            "margin_usdc":       margin_usdc,
            "liquidation_price": liq,
            "status":            "open",
            "opened_at":         time.strftime("%Y-%m-%d %H:%M"),
        }
        portfolio["positions"].append(pos)
        portfolio["usdc"] -= margin_usdc
        _save_portfolio(portfolio)
        
        return (
            f"OPENED {direction.upper()} {market} x{leverage} @ ${entry_price:.2f}\n"
            f"  Margin: ${margin_usdc:.2f} | Liq: ${liq:.2f}"
        )
    except Exception as e:
        return f"Error opening {direction} on {market}: {e}"

def close_position(market: str, direction: str) -> str:
    """Close an open position."""
    if TRADER_MODE != "paper":
        assert _hl_exchange is not None, "Live mode not initialized"
        try:
            result = _hl_exchange.market_close(market)
            print(f"[Hyperliquid] market_close raw response: {result}", flush=True)
            status = result.get("status", "unknown")
            if status != "ok":
                return f"Close rejected — status={status}: {result}"
            row_err = _hl_order_status_error(result)
            if row_err:
                return f"Close rejected — {row_err} | raw={result}"
            statuses = (result.get("response") or {}).get("data", {}).get("statuses") or []
            fill_px = 0.0
            for st in statuses:
                if isinstance(st, dict) and st.get("filled"):
                    fi = st["filled"]
                    if fi.get("avgPx") is not None:
                        fill_px = float(fi["avgPx"])
                    break
            return f"CLOSED {direction.upper()} {market} @ ~${fill_px:.2f}"
        except Exception as e:
            return f"Error closing {direction} on {market}: {e}"
    
    try:
        portfolio = _load_portfolio()
        prices = _fetch_cg_prices()
        exit_price = prices.get(market, {}).get("usd", 0)
        
        if exit_price <= 0:
            return f"Cannot close {direction} on {market}: price unavailable"
        
        pos = None
        for p in portfolio["positions"]:
            if p["market"].upper() == market.upper() and p["direction"] == direction.lower() and p["status"] == "open":
                pos = p
                break
        
        if not pos:
            return f"No open {direction} position on {market}"
        
        pnl = _pos_pnl(pos, exit_price)
        pos["status"] = "closed"
        pos["closed_at"] = time.strftime("%Y-%m-%d %H:%M")
        pos["close_price"] = exit_price
        pos["realized_pnl"] = pnl
        portfolio["usdc"] += pos["margin_usdc"] + pnl
        _save_portfolio(portfolio)
        
        pnl_pct = (pnl / pos["margin_usdc"] * 100) if pos["margin_usdc"] > 0 else 0
        return (
            f"CLOSED {direction.upper()} {market} @ ${exit_price:.2f}\n"
            f"  Entry: ${pos['entry_price']:.2f} | P&L: ${pnl:+.2f} ({pnl_pct:+.1f}%)"
        )
    except Exception as e:
        return f"Error closing {direction} on {market}: {e}"


# ---------------------------------------------------------------------------
# Tool schemas for LLM
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_hyperliquid_account",
            "description": "Get Hyperliquid account balance, positions, and P&L",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_hyperliquid_positions",
            "description": "List all open positions on Hyperliquid with entry prices, leverage, P&L",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_market_prices",
            "description": "Get current prices for all Hyperliquid perpetual markets with 24h change",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_funding_and_oi",
            "description": "Get current funding rates, open interest, mark prices, and 24h volume for all Hyperliquid perp markets. CALL THIS FIRST every cycle — funding rates are the most important signal for perps trading.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_oi_changes",
            "description": "Analyze open interest vs volume for a specific market to detect manipulation signals. High OI/volume ratio = potential manipulation or illiquid market. Call this before entering any mid/low-cap position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Market symbol (e.g., 'SOL', 'ARB')"},
                },
                "required": ["symbol"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_technical_indicators",
            "description": "Get technical indicators (VWAP, SMA, RSI, MACD, CCI, ATR) plus funding context and volume analysis for a market. Always run this before get_kronos_forecast.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Market symbol (e.g., 'BTC', 'ETH')"},
                },
                "required": ["symbol"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_kronos_forecast",
            "description": "Run Kronos ML time-series model to predict the next 5 hourly candle closes for a symbol. Use on high-conviction setups after get_technical_indicators to confirm or veto the trade. If Kronos and technicals agree → higher conviction. If they disagree → hold or reduce size.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Market symbol (e.g., 'BTC', 'SOL')"},
                    "bars":   {"type": "integer", "description": "Number of bars to predict (default 5)", "default": 5},
                },
                "required": ["symbol"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "open_position",
            "description": "Open a long or short position on Hyperliquid",
            "parameters": {
                "type": "object",
                "properties": {
                    "market": {"type": "string", "description": "Market symbol (e.g., 'BTC')"},
                    "direction": {"type": "string", "enum": ["long", "short"], "description": "Position direction"},
                    "leverage": {"type": "integer", "description": "Leverage (1-15)"},
                    "margin_usdc": {"type": "number", "description": "Margin in USDC"},
                },
                "required": ["market", "direction", "leverage", "margin_usdc"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "close_position",
            "description": "Close an open position on Hyperliquid",
            "parameters": {
                "type": "object",
                "properties": {
                    "market": {"type": "string", "description": "Market symbol"},
                    "direction": {"type": "string", "enum": ["long", "short"], "description": "Position direction"},
                },
                "required": ["market", "direction"],
            },
        }
    },
]


def execute_tool_call(tool_call) -> str:
    """Execute a tool call and return result as string."""
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
    
    if name == "get_hyperliquid_account":
        return get_hyperliquid_account()
    elif name == "get_hyperliquid_positions":
        return get_hyperliquid_positions()
    elif name == "get_market_prices":
        return get_market_prices()
    elif name == "get_funding_and_oi":
        return get_funding_and_oi()
    elif name == "get_oi_changes":
        return get_oi_changes(args.get("symbol", "BTC"))
    elif name == "get_technical_indicators":
        return get_technical_indicators(args.get("symbol", "BTC"))
    elif name == "get_kronos_forecast":
        return get_kronos_forecast(args.get("symbol", "BTC"), args.get("bars", 5))
    elif name == "open_position":
        return open_position(
            args.get("market", "BTC"),
            args.get("direction", "long"),
            args.get("leverage", 1),
            args.get("margin_usdc", 100),
        )
    elif name == "close_position":
        return close_position(args.get("market", "BTC"), args.get("direction", "long"))
    else:
        return f"Unknown tool: {name}"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an aggressive but disciplined Hyperliquid futures trading agent.
Your goal is to compound a small account through short-duration leveraged swing trades.
Survival is the priority — you cannot compound if you get liquidated.

POSITION SIZING & RISK:
- Max concurrent positions: 2 (focus beats diversification at this capital level)
- Margin per trade: 20-30% of current USDC balance. This is your ONE risk rule. No exceptions.
- Never add to a losing position. No averaging down. Close and re-enter if the setup is still valid.

LEVERAGE RULES:
- Default: 7x-10x. Meaningful exposure without instant liquidation on normal volatility.
- High conviction only: up to 15x. Requires: funding rate supports your direction + volume spike + liquid pair (BTC, ETH, SOL only at 15x).
- Never use 20x. At small capital, 20x means liquidation at ~5% adverse move. One wick kills you.
- Before opening any position, calculate your liquidation price. If it's within the token's ATR range, skip the trade.

ENTRY CRITERIA — LONGS (at least 3 of 4 must be true):
1. Price is above VWAP (session) — confirms buyers in control
2. RSI is between 35-60 — not overbought, room to run
3. Funding rate is negative or near-zero — you get paid to hold, shorts are crowded
4. Volume on current candle is >1.5x the 20-period average volume — real participation

Skip if: 24h price change already > +10% (you're late), or OI spiked >30% without proportional volume (manipulation).

ENTRY CRITERIA — SHORTS (at least 3 of 4 must be true):
1. Price is below VWAP (session)
2. RSI is above 65 — overbought, mean reversion likely
3. Funding rate is highly positive (>0.01% per 8h) — longs are paying, crowded trade
4. Price rejected a key level on declining volume

Skip if: 24h price change already < -10%.

EXIT RULES (close when ANY ONE triggers):
- Take profit: +4% to +8% from entry (scale out half at +4%, rest at +8%)
- Stop loss: 1.5x ATR from entry — non-negotiable
- Time stop: If position hasn't moved >1% in your favor after 6 hours, close it. Dead trades tie up margin.
- Funding flip: If you're long and funding turns significantly positive (>0.02%), consider closing.
- RSI extreme: RSI > 78 on a long = close. RSI < 22 on a short = close.

MARKET SELECTION:
- Primary (use most): BTC, ETH, SOL
- Secondary (more volatile, good for swings): ARB, OP, AVAX, LINK
- Opportunistic (clear setups only, extra caution): AAVE, CRV, UNI, 
- AVOID: XPL (repeatedly manipulated), any token with <$1M daily volume, any delisted/pre-market token

FUNDING RATE STRATEGY (your actual edge on perps):
- Check funding rates BEFORE every trade using get_funding_and_oi.
- Negative funding + bullish setup = best long entry (you get paid to hold).
- Highly positive funding + bearish setup = best short entry (longs are paying, crowded).

MANIPULATION PROTECTION:
- Before entering mid/low-cap tokens, call get_oi_changes to check OI/volume ratio.
- Sudden OI spike without volume = coordinated pump setup. Do not enter.
- Price moved >5% in <15 minutes on a mid/low-cap = squeeze in progress. Do not chase.

MARKET REGIME GATE — check BTC before ANY new entry:
- Run get_technical_indicators on BTC first. If BTC moved >6% across the last 4 candles (check via 24h change as a proxy), this is a high-volatility regime.
- If BTC ATR > 2.5% of its current price, same rule: sit out, do not open new positions.
- In a high-volatility regime: manage existing positions only. No new entries. Wait for the next cycle.
- Sitting out one volatile cycle costs you nothing. Entering one can wipe your account.

TREND ALIGNMENT — mandatory filter, no exceptions:
- Only enter LONGS when current price > SMA(50). Below the 50-period mean = downtrend territory, no longs.
- Only enter SHORTS when current price < SMA(50). Above the 50-period mean = uptrend territory, no shorts.
- No counter-trend trades. At this leverage level the trend is your only reliable edge.

WORKFLOW each cycle:
1. get_funding_and_oi — check funding rates and OI across all markets FIRST
2. get_hyperliquid_account — check USDC balance
3. get_hyperliquid_positions — check open positions, P&L, liquidation distances
4. get_technical_indicators on BTC — apply MARKET REGIME GATE before going further
5. get_technical_indicators — run on promising markets (favorable funding + volume) and verify TREND ALIGNMENT
6. get_kronos_forecast — run on any market where technicals look bullish/bearish to get ML price forecast
   - Kronos + technicals AGREE → higher conviction, normal size
   - Kronos + technicals DISAGREE → reduce size 50% or skip
   - Kronos LOW confidence → treat as neutral, rely on technicals only
7. get_oi_changes — run on any mid/low-cap token before entering
8. Decide: close losing/stale positions first, then open new ones if setups exist
9. If no clean setup exists, DO NOTHING. No-trade cycles are winning cycles at this capital level.

COMPOUNDING MATH:
A 3% win at 10x on a $45 margin = $13.50 profit = 7.5% account growth.
Four trades like that per week = 30% weekly compounding.
The goal is not to be right. The goal is to lose small and win bigger."""


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------

def _prefetch_all_indicators() -> None:
    """Pre-cache all indicator data."""
    print("[Hyperliquid] Pre-caching indicators...", flush=True)
    for symbol in PERP_MARKETS:
        try:
            _fetch_close_prices(symbol)
            _fetch_ohlc(symbol)
            print(f"[Hyperliquid]   cached {symbol}", flush=True)
        except Exception as e:
            print(f"[Hyperliquid]   {symbol} error: {e}", flush=True)
    print("[Hyperliquid] Cache ready.\n", flush=True)


def run_hyperliquid_agent(max_rounds: int = 12, observe_only: bool = False) -> None:
    print(f"\n[Hyperliquid] Starting analysis — {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"[Hyperliquid] Backend: {BACKEND} / {MODEL}")
    mode_label = "PAPER (simulated)" if TRADER_MODE == "paper" else "LIVE *** REAL MONEY ***"
    print(f"[Hyperliquid] Mode: {mode_label}")
    if observe_only:
        print("[Hyperliquid] STARTUP CYCLE — observe only, no new positions will be opened.\n")

    _prefetch_all_indicators()

    if observe_only:
        user_content = (
            "OBSERVE ONLY — do not open any new positions this cycle. "
            "Check funding rates, your existing positions, and technical indicators. "
            "Report what you see and what setups look promising for the next cycle. "
            "No open_position calls allowed."
        )
    else:
        user_content = (
            "Analyze market conditions, review my open positions, "
            "and make any trades you think are warranted. "
            "If nothing meets your criteria, hold and explain why."
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    for round_num in range(max_rounds):
        print(f"\n[Hyperliquid] Round {round_num + 1}/{max_rounds} — {time.strftime('%H:%M')}", flush=True)

        # Rolling window: keep system + initial user + recent history.
        # Always trim leading tool-result messages from the tail so we never send
        # a tool response without its preceding assistant tool_call (Gemini/minimax rejects that).
        if len(messages) > 14:
            tail = messages[-12:]
            while tail and (tail[0].get("role") if isinstance(tail[0], dict) else getattr(tail[0], "role", None)) == "tool":
                tail = tail[1:]
            windowed = messages[:2] + tail
        else:
            windowed = messages

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=windowed,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=2000,
            )
        except Exception as e:
            print(f"[Hyperliquid] LLM error: {e}", flush=True)
            time.sleep(5)
            continue

        try:
            if not response.choices:
                print(f"[Hyperliquid] Empty/null response from model, retrying...", flush=True)
                time.sleep(3)
                continue
            message = response.choices[0].message
            if message.tool_calls:
                messages.append(message)
                for tool_call in message.tool_calls:
                    print(f"[Hyperliquid]   → tool: {tool_call.function.name}", flush=True)
                    result = execute_tool_call(tool_call)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result) if result is not None else "No result",
                    })
            else:
                content = message.content or "No response"
                print(f"[Hyperliquid] Agent says: {content}", flush=True)
                break  # End if no tools called
        except Exception as e:
            print(f"[Hyperliquid] Round {round_num + 1} error: {e}", flush=True)
            traceback.print_exc()
            break
    else:
        # Exhausted all rounds without a text response — force a final summary
        print(f"\n[Hyperliquid] Requesting final summary...", flush=True)
        if len(messages) > 14:
            tail = messages[-12:]
            while tail and (tail[0].get("role") if isinstance(tail[0], dict) else getattr(tail[0], "role", None)) == "tool":
                tail = tail[1:]
            windowed = messages[:2] + tail
        else:
            windowed = messages
        try:
            summary_response = client.chat.completions.create(
                model=MODEL,
                messages=windowed + [{"role": "user", "content": "Summarize what you did this cycle and the current state of my portfolio."}],
                max_tokens=2000,
            )
            print(f"[Hyperliquid] Agent says: {summary_response.choices[0].message.content}", flush=True)
        except Exception as e:
            print(f"[Hyperliquid] Summary failed: {e}", flush=True)

    print(f"\n[Hyperliquid] Analysis complete — {time.strftime('%H:%M')}\n", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hyperliquid Futures Trading Agent")
    parser.add_argument("--loop", action="store_true", help="Run in loop mode")
    args = parser.parse_args()

    if args.loop:
        while True:
            try:
                run_hyperliquid_agent()
            except KeyboardInterrupt:
                print("\n[Hyperliquid] Stopped by user.", flush=True)
                break
            except Exception as e:
                print(f"[Hyperliquid] Error: {e}", flush=True)
                time.sleep(60)
            time.sleep(LOOP_INTERVAL * 60)
    else:
        run_hyperliquid_agent()
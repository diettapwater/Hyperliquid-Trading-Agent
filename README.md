# Hyperliquid Trading Agent

> ⚠️ **Disclaimer:** Educational project. **Not financial advice.** Trading perpetual futures with leverage is high risk — losses can exceed deposits. Use paper mode until you fully understand the code and your risk tolerance. Use live mode at your own risk.

An **LLM-driven perpetual futures agent** for [Hyperliquid](https://hyperliquid.xyz). The model reasons over market data via tool calls (prices, funding, open interest, technicals, ML forecasts), then decides whether to open/close leveraged positions — or stay flat.

**Stack:** Python · OpenAI-compatible chat completions · Hyperliquid Python SDK · *(optional)* [NeoQuasar Kronos](https://github.com/shiyu-coder/Kronos) ML forecaster.

---

## What it does

- Runs on a configurable loop (default 5 min per cycle)
- Scans ~15 perpetual markets — BTC, ETH, SOL, ARB, OP, AVAX, LINK, UNI, AAVE, CRV, and more
- Gives the LLM a toolkit and lets it decide:
  - `get_hyperliquid_account`, `get_hyperliquid_positions`
  - `get_technical_indicators` (SMA, RSI, MACD, VWAP, ATR, volume ratio)
  - `get_funding_and_oi`, `get_oi_changes`
  - `get_kronos_forecast` *(optional, ML-based price forecast)*
  - `open_long`, `open_short`, `close_position`
- **Paper mode:** real market data + indicators, trades simulated in `hyperliquid_portfolio.json`
- **Live mode:** real orders executed through the Hyperliquid SDK on mainnet

Supports multiple LLM backends out of the box: **Groq**, **Google Gemini**, **OpenRouter**, **NanoGPT**.

---

## Example cycle

<details>
<summary><strong>Click to expand — a real paper-mode run (6 tool rounds → no-trade decision)</strong></summary>

```
[Hyperliquid] Kronos model loaded.

[Hyperliquid] Starting analysis — 2026-04-20 16:22
[Hyperliquid] Backend: nanogpt / qwen3.5-27b:thinking
[Hyperliquid] Mode: PAPER (simulated)
[Hyperliquid] Pre-caching indicators...
[Hyperliquid]   cached UNI, AAVE, BTC, ETH, SUI, SOL, ARB, GRIFFAIN, CRV,
                MATIC, LINK, TRUMP, OP, SPX, AVAX
[Hyperliquid] Cache ready.

[Hyperliquid] Round 1/12 — 16:22
  → tool: get_funding_and_oi
  → tool: get_hyperliquid_account
  → tool: get_hyperliquid_positions

[Hyperliquid] Round 2/12 — 16:23
  → tool: get_technical_indicators

[Hyperliquid] Round 3/12 — 16:23
  → tool: get_technical_indicators  (x3 — scanning multiple markets)

[Hyperliquid] Round 4/12 — 16:23
  → tool: get_oi_changes
  → tool: get_kronos_forecast  (x2)

[Hyperliquid] Round 5/12 — 16:23
  → tool: get_kronos_forecast
  → tool: get_technical_indicators

[Hyperliquid] Round 6/12 — 16:24
  → tool: get_hyperliquid_positions
  → tool: get_hyperliquid_account

[Hyperliquid] Round 7/12 — 16:24
[Hyperliquid] Agent says:

## Market Analysis & Trading Decision

### Account Status
- Balance: $180 USDC
- Open Positions: 0
- Unrealized P&L: $0.00

### Market Regime (BTC)
NORMAL — trading allowed.
- BTC 24h change: -0.36% (well within <6% threshold)
- BTC ATR: 0.21% of price (below 2.5% high-vol threshold)

### Long setups (3 of 4 criteria required)

| Market | Price > VWAP | RSI 35-60   | Funding < 0 | Vol > 1.5x | Score |
|--------|:------------:|:-----------:|:-----------:|:----------:|:-----:|
| BTC    | ✓            | ✗ (65.81)   | ✓           | ✗ (0.51x)  | 2/4   |
| ETH    | ✓            | ✓ (59.61)   | ✓           | ✗ (0.34x)  | 3/4   |
| SOL    | ✓            | ✓ (58.31)   | ✓           | ✗ (1.12x)  | 3/4   |
| ARB    | ✓            | ✓ (56.18)   | ✓           | ✗ (0.20x)  | 3/4 ⚠ |
| OP     | ✓            | ✓ (59.25)   | ✓           | ✗ (0.11x)  | 3/4   |

### Findings
- Universal volume blocker — every market is below average volume.
  SOL closest at 1.12x but still fails the 1.5x threshold.
- ARB OI/Volume ratio 1.95 (~manipulation signal) + Kronos forecast DOWN
  contradicts bullish technicals → NO TRADE.
- ETH & SOL: 3/4 criteria but no volume confirmation = low conviction.

## DECISION: HOLD — no trades

Why:
1. Volume criterion failed across all markets — 1.5x is non-negotiable
   at 7–10x leverage (wick-liquidation risk).
2. ARB shows clear manipulation signals.
3. No high-conviction setups exist — ETH/SOL miss volume.
4. Preservation > aggression — one bad low-volume trade at 10x can wipe
   15–20% of the account.

Waiting for:
- Volume spike >1.5x on ETH, SOL, or BTC with criteria intact
- Kronos + technicals agreement with moderate+ confidence
- Funding rate advantage (currently slightly negative — good for longs
  when volume arrives)

Next cycle: re-scan when volume normalizes. The setup will be there —
patience compounds.

[Hyperliquid] Analysis complete — 16:24
```

A "no-trade cycle" is a feature, not a bug — the rules are tuned to preserve capital when high-conviction signals aren't present.

</details>

---

## Architecture

Same 4-concept pattern I use across all my trading agents:

```
  ┌────────────────────────────────────────────┐
  │  LLM  (Groq / Gemini / OpenRouter / NGPT) │
  └─────────────┬──────────────────────────────┘
                │  1. tool_call(name, args)
                ▼
  ┌────────────────────────────────────────────┐
  │  TOOL SCHEMAS  — JSON function definitions │
  └─────────────┬──────────────────────────────┘
                │  2. execute_tool_call(...)
                ▼
  ┌────────────────────────────────────────────┐
  │  TOOL IMPLEMENTATIONS                       │
  │   · CoinGecko — prices, indicators          │
  │   · Hyperliquid SDK — account, positions,   │
  │     open/close orders (live)                │
  │   · Kronos ML — short-horizon forecast      │
  │   · Paper portfolio — local JSON state      │
  └─────────────┬──────────────────────────────┘
                │  3. tool_result back to LLM
                ▼
  ┌────────────────────────────────────────────┐
  │  AGENT LOOP  — chat → tools → chat → ...   │
  │  up to N rounds per cycle                   │
  └────────────────────────────────────────────┘
```

1. **Tool schemas** — JSON definitions of what the model can call
2. **Tool implementations** — Python functions that fetch data or execute trades
3. **`execute_tool_call`** — routes the model's chosen tool + args to the right impl
4. **Agent loop** — chat → tool call(s) → results → chat again, until the model produces a final analysis

---

## Setup

```bash
git clone https://github.com/diettapwater/Hyperliquid-Trading-Agent.git
cd Hyperliquid-Trading-Agent
pip install -r requirements.txt

cp .env.example .env     # then fill it in
python hyperliquid_agent.py           # single cycle
python hyperliquid_agent.py --loop    # every N minutes
```

### Required `.env` keys

| Key | Required | Notes |
|-----|----------|-------|
| `TRADER_MODE` | yes | `paper` (default) or `live` |
| `COINGECKO_API_KEY` | yes | Free demo key from [coingecko.com/en/api](https://coingecko.com/en/api) |
| `LOREMASTER_BACKEND` | yes | `groq`, `google`, `openrouter`, or `nanogpt` |
| `GROQ_API_KEY` / `GOOGLE_API_KEY` / `OPENROUTER_API_KEY` / `NANOGPT_API_KEY` | one of | Matches your chosen backend |
| `HYPERLIQUID_API_KEY` | live only | Your Hyperliquid wallet or agent key address |
| `HYPERLIQUID_API_SECRET` | live only | Private key (supports agent-key mode: main-wallet address in `HYPERLIQUID_API_KEY`) |
| `TRADER_STARTING_USDC` | no | Paper starting balance (default 100) |
| `CB_LOOP_MINUTES` | no | Loop interval in minutes (default 5) |

See [`.env.example`](.env.example) for a ready-to-fill template.

---

## Strategy (current rules)

**Entry (long):**
- Market regime: BTC 24h change <6%, BTC ATR <2.5% of price
- Score 3-of-4 criteria: price > VWAP · RSI 35-60 · funding < 0 · volume > 1.5x avg
- Max 1 concurrent position
- Sizing: 50–70% of USDC, leverage 7–10x (up to 20x on BTC/ETH/SOL only for high-conviction)

**Exit:**
- Scale out half at +6%, remainder at +12%
- Stop loss: 1× ATR
- Time stop: close dead positions after 4 hours with no movement

**Hard blockers (no trade):**
- OI/Volume ratio near 2.0 — manipulation / illiquid signal
- Kronos forecast conflicts with technicals
- No market scores ≥3/4

All of these live in the system prompt — tune them in `hyperliquid_agent.py` to match your risk profile.

---

## Paper mode vs Live mode

- **Paper (default):** real market data, real indicators, real LLM decisions — trades simulated in `hyperliquid_portfolio.json`. Start here.
- **Live:** same logic, real orders placed through the Hyperliquid Python SDK. Supports both direct-key mode (private key = main wallet) and agent-key mode (private key is an agent key; `HYPERLIQUID_API_KEY` is the main wallet address).

Flip with `TRADER_MODE=paper` / `TRADER_MODE=live` in `.env`.

---

## Optional: Kronos ML forecasting

If you clone the [NeoQuasar Kronos](https://github.com/shiyu-coder/Kronos) repo into `kronos_proto/repo/`, the agent will load `Kronos-small` on startup and expose a `get_kronos_forecast` tool. Without it, the agent just skips the tool and decides from technicals + funding alone.

```bash
git clone https://github.com/shiyu-coder/Kronos.git kronos_proto/repo
pip install pandas torch   # torch per your CUDA setup
```

---

## Known caveats (fixed)

- **`choices=None` from some backends** (minimax via NanoGPT) — guarded with `if not response.choices: continue`
- **Gemini 400 on rolling-window trim** — leading `tool`-role messages are trimmed before send; `messages[:2]` (system + user) are always preserved
- **`&` in item names** — strips XML parsing on some backends; stick to ASCII display names

---

## License

MIT — see [LICENSE](LICENSE)

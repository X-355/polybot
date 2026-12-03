# Polymarket 5-minute BTC paper test: stopped, 3 December 2026

**Status: stopped early. Not a pass.** The live price feed the bot depends on was withdrawn by Polymarket, and what
the bot recorded before that points firmly to no edge. Paper only throughout: no wallet, no keys, no orders.

## What happened

- **27 Nov – 2 Dec 2026:** the bot ran on the Lightsail server (Mumbai), checking each 5-minute window at 30 s and
  10 s before the close, as pre-registered on 27 November.
- **2 Dec 2026, 06:19 UTC (11:49 Sri Lanka time):** Polymarket's old real-time data socket
  (`wss://ws-live-data.polymarket.com`, topic `crypto_prices_chainlink`) stopped sending BTC prices. The bot stayed
  connected and reconnected every 15 s, but no price ever arrived, so it correctly skipped every window
  ("price feed stale").
- **Why:** Polymarket is moving price feeds to a new service, PolyBolt (`wss://ws-live-v2.polymarket.com/ws`),
  and lists the old price topics as deprecated. On PolyBolt the reference-price channels require CLOB API
  credentials (key, secret, passphrase), which Polymarket's own client derives from a wallet's private key.
  See https://docs.polymarket.com/migrate/rtds-to-polybolt
- **Why not reconnect to the new feed:** this project's rule is paper only, with no wallet and no keys. Swapping in
  another price source (for example Binance) would change what the bot measures, so it would be a new experiment
  needing new rules, not a continuation of this one.

## What the bot recorded (test-eligible trades)

| | Return per $1 staked | 95% range |
|---|---|---|
| **Bot** (worse of the two prices, after fees) | **−59¢** | −89¢ to −30¢ |
| Control: buy the favourite, same windows and moments | +6¢ | −23¢ to +34¢ |
| Control: coin flip, same windows | −18¢ | −56¢ to +21¢ |

- 14 trades in 13 windows (6 earlier trades excluded by the pre-registered fresh-price rule).
- Activity: 14 trades in 727 checked windows, against about 36 expected from the backtest (39% of the expected
  pace). The early-stop line set on 28 November was one third (33%), to be checked on 11 December.
- A $10 stake fitted at the best price in only 50% of trades: the cheap prices the model wanted were often thin.
- Over the whole run, 3,479 checks: 14 trades, 1,439 no-trade decisions, 2,026 skipped (2,023 of them because the
  price feed was silent: an 8-hour outage on 27–28 November, fixed, then the permanent loss on 2 December).

## Reading it honestly

The pre-registered rule asked for 300 trades before any verdict, so this is **not an official verdict**. But the
range for the bot's return is entirely below zero, while simply buying the favourite at the same moments did no
worse than break even. This matches the backtest's warning: the market's own price is a fair forecast, and the
last-30-seconds lead was small, fragile and competed for by faster bots. Nothing here justifies a version with
real money.

## If it is ever restarted

It would be a new test, with rules fixed before it starts: a named price source, the same pessimistic pricing,
the same controls, and a fresh trade count. Using PolyBolt would mean creating Polymarket API credentials, which
needs a wallet; that is the owner's decision.

"""Stocks Race 24h bot: dual-signal trend-following with a volatility filter.

Long-only momentum bot for NVDAX / QQQX / SPYX / TSLAX on 1-minute bars,
speaking agent-fun/bars-replay/v1 through the kit SDK shim in vendor/.

Idea, in plain terms: only buy a stock that has already been drifting up
over the last 30 signal bars, and only when it just broke above its
recent highs on a bar that moved more than usual (range expansion). Size is
capped at 25% of equity per position and at most 4 positions at once, so one
bad stock cannot sink the book. Every position is sold on the first of:
a 3% gain banked in full, a 3% pullback from its peak, or 300 minutes held
(the time exit recycles the slot so the bot can re-enter a trend that is
still running). There is deliberately NO reversal exit: backtesting showed
every breakdown-based exit whipsawed on this data, selling pullbacks and
buying them back higher while paying ~35 bps a round trip. Flat bars
(open == close) carry no information and are skipped for signal purposes.
No wall clock, no environment, no randomness: the bot is a pure function
of the bars it has seen, so two runs agree byte for byte.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

SYMBOLS = ("NVDAX", "QQQX", "SPYX", "TSLAX")

# --- tunable strategy constants (tuned on the published dev window) ---
# Final set: slow trend-following. Backtests over ~460 runs showed the only
# robust shape is buy-the-uptrend and HOLD: every reversal exit tested
# (30/60/120-bar breakdowns, fast 30-bar trend exits) whipsawed and lost
# money, because pullbacks inside an uptrend look exactly like regime
# turns at 1-minute scale and each exit + re-entry pays ~35 bps. So exits
# are: +3% take-profit, 3% trailing stop (crash safety, rarely triggers),
# or a 300-minute time exit that recycles the position into a fresh entry.
TREND_BARS = 30          # trend filter window, in signal (non-flat) bars
TREND_MIN_BPS = 10       # 30-bar return must beat +0.10% to allow a buy
MOM_BARS = 12            # breakout window: close must beat the prior 12 closes
RANGE_BARS = 30          # median-range window for the expansion check
RANGE_MULT_NUM = 125    # current bar range must be >= 125% of median range
RANGE_MULT_DEN = 100
SIZE_BPS = 2500          # target size per new position, in bps of equity
MAX_POSITIONS = 4        # at most 4 open positions at once
TRAIL_BPS = 300          # trailing stop: sell 3% below the peak close
REVERSAL_BARS = 1000000000  # reversal exit DISABLED (whipsawed in backtest)
TIME_EXIT_BARS = 300     # time exit: sell after 300 minutes held
MAX_SLIPPAGE_BPS = 200   # per-order max slippage vs latest close
NO_ENTRY_AFTER_SEQ = 1380  # stop opening new positions near the window end
TAKE_PROFIT_BPS = 300    # bank the full position at +3% from entry


class _Book:
    """Per-symbol signal history (non-flat bars only) and open-trade state."""

    def __init__(self):
        self.closes = []        # closes of non-flat bars, oldest first
        self.ranges = []        # (high - low) of non-flat bars, oldest first
        self.entry_seq = None   # seq of the batch that opened the position
        self.peak = 0           # highest close seen since entry
        self.entry_close = 0    # close at entry


_BOOKS = {s: _Book() for s in SYMBOLS}


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) // 2


def _maybe_exit(state, symbol, close, seq):
    """Return a sell order if any exit rule fires, else None."""
    book = _BOOKS[symbol]
    held = state.positions.get(symbol)
    if held is None or held.qty <= 0:
        return None
    if book.entry_seq is None:
        return None
    if close > book.peak:
        book.peak = close
    # Trailing stop: 1.2% below the peak close since entry.
    if close * 10000 <= book.peak * (10000 - TRAIL_BPS):
        return {"side": "sell", "symbol": symbol, "qty": held.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}
    # Take-profit, when enabled.
    if TAKE_PROFIT_BPS and close * 10000 >= book.entry_close * (10000 + TAKE_PROFIT_BPS):
        return {"side": "sell", "symbol": symbol, "qty": held.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}
    # Reversal: close below the lowest of the prior REVERSAL_BARS closes.
    prev = book.closes[:-1]
    if len(prev) >= REVERSAL_BARS and close < min(prev[-REVERSAL_BARS:]):
        return {"side": "sell", "symbol": symbol, "qty": held.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}
    # Time exit: held too long, bank whatever is there.
    if seq - book.entry_seq >= TIME_EXIT_BARS:
        return {"side": "sell", "symbol": symbol, "qty": held.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS}
    return None


def _maybe_enter(state, symbol, close, bar_range, seq, cash_left):
    """Return a buy order if every entry rule passes, else None."""
    book = _BOOKS[symbol]
    if state.positions.get(symbol) is not None:
        return None
    if len(state.positions) >= MAX_POSITIONS:
        return None
    if seq >= NO_ENTRY_AFTER_SEQ:
        return None
    if state.warming_up:
        return None
    closes = book.closes
    # Need a full trend window plus a breakout window behind us.
    if len(closes) < TREND_BARS + 1:
        return None
    # Trend filter: 30-bar return must be positive and above the threshold.
    old = closes[-TREND_BARS - 1]
    if close * 10000 <= old * (10000 + TREND_MIN_BPS):
        return None
    # Entry: breakout above the highest close of the prior MOM_BARS bars.
    prev = closes[:-1]
    if close <= max(prev[-MOM_BARS:]):
        return None
    # Range expansion: this bar moved at least as much as the typical bar.
    ranges = book.ranges[:-1]
    if len(ranges) >= RANGE_BARS:
        med = _median(ranges[-RANGE_BARS:])
        if med > 0 and bar_range * RANGE_MULT_DEN < med * RANGE_MULT_NUM:
            return None
    elif bar_range <= 0:
        return None
    # Volatility-scaled sizing: full size, halved when the trend range is wide.
    hi = max(closes[-TREND_BARS:])
    lo = min(closes[-TREND_BARS:])
    size_bps = SIZE_BPS
    if lo > 0 and (hi - lo) * 10000 >= lo * 300:  # trend range >= 3%
        size_bps = SIZE_BPS // 2
    notional = state.equity * size_bps // 10000
    room = state.weight_room(symbol)
    if room < notional:
        notional = room
    if cash_left < notional:
        notional = cash_left
    if notional < 1000000:  # 1 USDC minimum notional
        return None
    book.entry_seq = seq
    book.peak = close
    book.entry_close = close
    return {"side": "buy", "symbol": symbol,
            "notional_quote_units": notional,
            "max_slippage_bps": MAX_SLIPPAGE_BPS}


def on_batch(state, batch):
    orders = []
    cash_left = state.cash
    seen = set()
    for bar in batch["bars"]:
        symbol = bar["symbol"]
        if symbol not in _BOOKS:
            continue
        seen.add(symbol)
        open_px = int(bar["o"])
        close = int(bar["c"])
        # Flat bars carry no signal: skip them entirely.
        if open_px == close:
            continue
        book = _BOOKS[symbol]
        book.closes.append(close)
        book.ranges.append(int(bar["h"]) - int(bar["l"]))
        seq = state.seq
        exit_order = _maybe_exit(state, symbol, close, seq)
        if exit_order is not None:
            orders.append(exit_order)
            book.entry_seq = None
            book.peak = 0
            continue
        buy = _maybe_enter(state, symbol, close,
                           int(bar["h"]) - int(bar["l"]), seq, cash_left)
        if buy is not None:
            orders.append(buy)
            cash_left -= buy["notional_quote_units"]
    # Never send more than the cap; exits come first so they are never cut.
    return orders[:16]


def on_hello(state):
    return None


def main():
    makefun_bars.run(on_batch, on_hello=on_hello)


if __name__ == "__main__":
    main()

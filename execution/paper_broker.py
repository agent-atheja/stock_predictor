"""Paper-trading broker — the deployment dry-run before any real capital.

Runs once per session (the daily driver calls it every weekday) and does one of two things:

  MARK-ONLY (most days)
    1. Mark existing positions to the latest prices → update NAV, peak, drawdown.
    2. Kill switch: if drawdown from peak exceeds the limit, go flat and stop — this is
       checked EVERY session, never deferred to the cadence.
    3. Record the NAV point and stop. No orders, no cost.

  REBALANCE (every `horizon_days` trading sessions)
    4. Build the target long-only, sector-capped book from the model's latest signals.
    5. Apply the regime de-gross factor, generate orders, charge round-trip costs.
    6. Persist positions + NAV history so P&L can be reconciled against the backtest.

**Why the cadence gate.** The label is a 5-trading-day forward return and `backtest.engine.
_rebalance_dates` steps the book on non-overlapping `horizon`-spaced dates — that spacing is what
produces the validated `avg_turnover` and Sharpe. Rebalancing daily against a 5-day label pays the
same ~29% round trip five times to capture one holding period; measured on the live paper book,
that friction (₹22k over 9 daily rebalances, 2.2% of NAV) was the whole of its underperformance.
Paper must step on the same clock as the backtest or the two are not comparable.

Deliberately long-only (deployable without shorting) and reuses the SAME portfolio construction
as the backtest, so paper P&L should track the backtest for the same dates (a key validation).

Run:  python -m execution.paper_broker            # one step (idempotent per date)
      python -m execution.paper_broker rebalance --force   # step the book regardless of cadence
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from backtest.costs import liquidity_bucket, roundtrip_cost_rate
from backtest.portfolio import _sector_map, build_book
from core.config import load_config, resolve
from core.logging_setup import get_logger, stage
from models.dataset import apply_universe_filter, load_gold, make_xy
from models.loader import load_final_model

log = get_logger(__name__)

STARTING_CAPITAL = 1_000_000.0   # ₹10L notional paper book
KILL_SWITCH_DD = 0.20            # go flat if drawdown from peak exceeds 20%


def _state_path():
    return resolve(load_config().model.registry_dir) / "paper_portfolio.json"


def _load_state() -> dict:
    p = _state_path()
    if p.exists():
        return json.loads(p.read_text())
    return {"nav": STARTING_CAPITAL, "peak_nav": STARTING_CAPITAL, "cash": STARTING_CAPITAL,
            "positions": {}, "last_prices": {}, "history": [], "halted": False}


def _save_state(state: dict) -> None:
    _state_path().write_text(json.dumps(state, indent=2, default=str))


def _score_universe() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Score the latest tradable universe with the served model.

    Returns ([date, symbol, score, price, ...], trading calendar). The calendar is the set of
    session dates the universe actually has bars for — the cadence gate counts *sessions*, not
    calendar days, so holidays and long weekends don't drift the book off the backtest's clock.
    """
    gold = load_gold()
    univ = apply_universe_filter(gold)
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(univ["date"].unique())))
    as_of = univ["date"].max()
    today = univ[univ["date"] == as_of].copy()
    X, _, meta = make_xy(today, require_label=False)
    meta = meta.assign(score=load_final_model().predict(X))
    prices = today.set_index("symbol")["adj_close"]
    meta["price"] = meta["symbol"].map(prices)
    meta["turnover_cr_20d"] = meta["symbol"].map(today.set_index("symbol")["turnover_cr_20d"])
    meta["vol_21d"] = meta["symbol"].map(today.set_index("symbol")["vol_21d"])
    meta["regime_vol"] = today["regime_vol"].iloc[0]
    return meta.assign(as_of=as_of), calendar


def _mark_to_market(state: dict, prices: dict[str, float]) -> None:
    """Update each position's value by its price change since the last mark; refresh NAV."""
    pos_value = 0.0
    for sym, val in list(state["positions"].items()):
        last = state["last_prices"].get(sym)
        cur = prices.get(sym)
        if last and cur and last > 0:
            state["positions"][sym] = val * (cur / last)
        pos_value += state["positions"][sym]
    state["nav"] = state["cash"] + pos_value
    state["peak_nav"] = max(state["peak_nav"], state["nav"])


def _cadence_days(cfg) -> int:
    """Sessions between rebalances. Defaults to the label horizon — the backtest's own spacing."""
    return int(getattr(cfg.backtest, "rebalance_every_days", None) or cfg.label.horizon_days)


def _last_rebalance_date(state: dict) -> str | None:
    """Date of the most recent history row that actually traded. Rows written before the cadence
    gate existed have no `rebalanced` key and were all rebalances — hence the True default."""
    for h in reversed(state.get("history", [])):
        if h.get("rebalanced", True):
            return h["date"]
    return None


def _sessions_since(calendar: pd.DatetimeIndex, start: str, end: str) -> int:
    """Trading sessions strictly after `start` through `end` inclusive."""
    cal = pd.DatetimeIndex(calendar)
    return int(((cal > pd.Timestamp(start)) & (cal <= pd.Timestamp(end))).sum())


def _is_due(state: dict, calendar: pd.DatetimeIndex, as_of: str, every: int) -> tuple[bool, int]:
    """(due?, sessions held) — an empty book or a first run is always due."""
    last = _last_rebalance_date(state)
    if last is None:
        return True, 0
    held = _sessions_since(calendar, last, as_of)
    return held >= every, held


def rebalance(force: bool = False) -> dict:
    """One paper step for the latest session. Marks to market every run; trades only when the
    cadence is due, the kill switch fires, or `force` is set."""
    cfg = load_config()
    with stage(log, "paper-rebalance"):
        state = _load_state()
        scored, calendar = _score_universe()
        as_of = str(pd.Timestamp(scored["as_of"].iloc[0]).date())
        prices = dict(zip(scored["symbol"], scored["price"]))

        if state["history"] and state["history"][-1]["date"] == as_of:
            log.info("Already stepped for %s — idempotent no-op.", as_of)
            return state

        _mark_to_market(state, prices)

        drawdown = state["nav"] / state["peak_nav"] - 1
        if drawdown <= -KILL_SWITCH_DD:
            state["halted"] = True

        every = _cadence_days(cfg)
        due, held = _is_due(state, calendar, as_of, every)
        # The kill switch overrides the cadence — a breach goes flat on the session it happens.
        trade = state["halted"] or due or force

        if trade:
            target = {} if state["halted"] else _target_book(scored, state["nav"], cfg)
            if state["halted"]:
                log.warning("KILL SWITCH active (drawdown %.1f%%) — going flat.", drawdown * 100)
            cost = _apply_orders(state, target, scored, prices)
        else:
            cost = 0.0
            log.info("Cadence hold: %d/%d sessions since last rebalance — mark-to-market only.",
                     held, every)

        state["last_prices"] = {**state["last_prices"], **prices}
        state["history"].append({"date": as_of, "nav": round(state["nav"], 2),
                                 "drawdown": round(drawdown, 4), "cost": round(cost, 2),
                                 "n_positions": len(state["positions"]),
                                 "halted": state["halted"], "rebalanced": bool(trade)})
        _save_state(state)
        log.info("Paper NAV %s: ₹%.0f (dd %.1f%%, %d positions, cost ₹%.0f) [%s]",
                 as_of, state["nav"], drawdown * 100, len(state["positions"]), cost,
                 "rebalanced" if trade else f"hold {held}/{every}")
    return state


def _check_book_shape(book: pd.DataFrame, scored: pd.DataFrame, cfg) -> None:
    """Two independent canaries on the live book.

    1. **Sector-map resolution.** If `config/sectors.csv` is populated but nothing in the scored
       universe joins to it, that is a symbol-format mismatch, not a data gap. This is the check
       that would have caught 2026-08-13/14, when the MDS Silver cutover leaked `SYMBOL.NS` into
       Gold (fixed in c5e9d78) and the book silently built 6 names instead of 20 for two
       rebalances. It runs regardless of book size, because `_select_with_sector_cap` no longer
       collapses unmapped names into one capped bucket — the book now comes back full-sized, so
       size alone can no longer be relied on to expose the mismatch.
    2. **Book size.** Still worth warning about on its own: under the session cadence a malformed
       book is held for `horizon_days` rather than one session.
    """
    smap = _sector_map()
    if smap and len(scored):
        resolved = sum(1 for s in scored["symbol"] if s in smap)
        if resolved == 0:
            log.error("No scored symbol resolves in config/sectors.csv (%d candidates) — this is "
                      "a symbol-format mismatch (e.g. a '.NS' suffix leaking through), not a "
                      "coverage gap. Sample: %s", len(scored), list(scored["symbol"][:3]))
        elif resolved < 0.5 * len(scored):
            log.warning("Only %d/%d scored symbols resolve in config/sectors.csv — sector caps "
                        "are mostly inoperative.", resolved, len(scored))

    n, want = len(book), cfg.backtest.top_n
    if n < want and len(scored) >= want:
        log.warning("Book is short: %d names, expected %d (%d candidates scored).",
                    n, want, len(scored))


def _target_book(scored: pd.DataFrame, nav: float, cfg) -> dict[str, float]:
    """Long-only sector-capped book (rupee value per symbol), scaled by the regime factor."""
    book = build_book(scored.rename(columns={"score": "score"}))
    book = book[book["weight"] > 0]
    _check_book_shape(book, scored, cfg)
    if book.empty:
        return {}
    book["weight"] /= book["weight"].sum()
    regime = int(scored["regime_vol"].iloc[0]) if pd.notna(scored["regime_vol"].iloc[0]) else 1
    scaling = getattr(cfg.backtest, "regime_gross_scaling", [1, 1, 1])
    factor = scaling[regime] if 0 <= regime < len(scaling) else 1.0
    return {row["symbol"]: row["weight"] * nav * factor for _, row in book.iterrows()}


def _apply_orders(state: dict, target: dict[str, float], scored: pd.DataFrame, prices: dict) -> float:
    """Move positions to target, charging per-name round-trip cost on traded value.

    Costs come out of NAV before the book is sized, then the target is rescaled to the NAV that
    survives. Charging afterwards left `cash` negative by exactly the cost — the book was carrying
    a small financed overhang (100.1% gross) that grew with every rebalance.
    """
    liq = dict(zip(scored["symbol"], scored["turnover_cr_20d"]))
    current = state["positions"]
    symbols = set(current) | set(target)
    total_cost = 0.0
    for sym in symbols:
        traded = abs(target.get(sym, 0.0) - current.get(sym, 0.0))
        if traded <= 0:
            continue
        bucket = liquidity_bucket(liq.get(sym, 100.0) if pd.notna(liq.get(sym, np.nan)) else 100.0)
        total_cost += traded * roundtrip_cost_rate(bucket, bucket)

    gross = sum(v for v in target.values() if v > 0)
    state["nav"] -= total_cost
    scale = (state["nav"] / gross) if gross > 0 else 0.0
    state["positions"] = {s: v * scale for s, v in target.items() if v > 0}
    state["cash"] = state["nav"] - sum(state["positions"].values())
    return total_cost


def status() -> dict:
    """Print a compact paper-book readout (NAV, return, drawdown, top holdings, recent history).
    Read-only — safe to run any time, including in monitoring/cron."""
    state = _load_state()
    nav, peak = state["nav"], state["peak_nav"]
    ret = nav / STARTING_CAPITAL - 1
    dd = nav / peak - 1
    hist = state["history"]
    last = hist[-1]["date"] if hist else "—"
    n_reb = sum(1 for h in hist if h.get("rebalanced", True))
    every = _cadence_days(load_config())
    last_reb = _last_rebalance_date(state) or "—"
    print(f"\n== Paper book ==")
    print(f"  as of         : {last}   ({len(hist)} session(s), {n_reb} rebalance(s))")
    print(f"  cadence       : every {every} sessions   (last traded {last_reb})")
    print(f"  NAV           : ₹{nav:,.0f}   (start ₹{STARTING_CAPITAL:,.0f})")
    print(f"  total return  : {ret:+.2%}")
    print(f"  drawdown      : {dd:+.2%}   (peak ₹{peak:,.0f})")
    print(f"  kill switch   : {'HALTED' if state.get('halted') else 'armed'} "
          f"(trips at {-KILL_SWITCH_DD:.0%})")
    print(f"  positions     : {len(state['positions'])}")
    if state["positions"]:
        top = sorted(state["positions"].items(), key=lambda kv: -kv[1])[:5]
        for sym, val in top:
            print(f"      {sym:12s} ₹{val:,.0f}  ({val/nav:.1%})")
    if hist:
        print("  recent NAV    :")
        for h in hist[-5:]:
            tag = "REBAL" if h.get("rebalanced", True) else "hold "
            print(f"      {h['date']}  {tag}  ₹{h['nav']:,.0f}  dd {h['drawdown']:+.2%}  "
                  f"cost ₹{h['cost']:,.0f}  n={h['n_positions']}")
    print()
    return state


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    cmd = args[0] if args and not args[0].startswith("-") else "rebalance"
    if cmd == "status":
        status()
    else:
        rebalance(force="--force" in args)

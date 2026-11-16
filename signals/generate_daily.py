"""Daily ranked signals — score the latest tradable universe with the served model.

Produces a ranked watchlist for the most recent available Gold date and splits it into
long / short buckets (top_n / bottom_n from config). Written to registry as parquet + CSV.
This is the NEXT-phase serving path; it reuses the exact universe filter + feature set as
training, so a signal for date D equals what the backtest used for D (verifiable).

Run:  python -m signals.generate_daily
      python -m signals.generate_daily --as-of 2026-09-22   # backfill one date
      python -m signals.generate_daily --catch-up-only      # publish missed dates, nothing else

``--as-of`` scores a past Gold date and ONLY publishes it to stock_predictions. It
never touches ``signals_latest.*`` — that is the live book the paper trader reads,
and a backfill overwriting it would rebalance today on a stale date's ranking.

**Catch-up is automatic since 2026-11-16.** This used to score only the newest Gold
date, so whenever MDS published two sessions in one run — a missed 07:00 slot, or a
holiday weekend with a Muhurat session — the older one was never scored: 2026-11-06
(published together with the 11-08 Muhurat) and 2026-11-12 (published with 11-13
after the Fri 07:00 run never happened) both have no xsrank book. After the live
book is written, every Gold session in the last ``CATCH_UP_LOOKBACK_DAYS`` that this
app has never published is now scored and published the ``--as-of`` way. It runs
after the live book and is fail-soft, so it cannot delay or alter the rebalance.

What a caught-up date is and is not: the same Gold row and the same feature set the
live run would have used, scored by the model serving *now*. Within the lookback
that is the model that would have served it unless a promotion happened in between;
``meta.prediction_run.job = 'catch_up'`` marks these rows so that case stays visible.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from core.config import load_config, resolve
from core.logging_setup import get_logger, stage
from models.dataset import apply_universe_filter, load_gold, make_xy
from models.loader import load_final_model

log = get_logger(__name__)

# Long enough to cover a holiday week plus a few lost runs; short enough that a
# caught-up date is still one the current model would plausibly have served.
CATCH_UP_LOOKBACK_DAYS = 21


def _rank(univ: pd.DataFrame, as_of: pd.Timestamp, model, cfg) -> pd.DataFrame:
    day = univ[univ["date"] == as_of]
    if day.empty:
        raise SystemExit(f"no Gold rows for {as_of.date()} — rebuild Gold first")
    X, _, meta = make_xy(day, require_label=False)
    meta = meta.assign(score=model.predict(X))
    ranked = meta.sort_values("score", ascending=False).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    ranked["bucket"] = "hold"
    ranked.loc[ranked["rank"] <= cfg.backtest.top_n, "bucket"] = "long"
    if cfg.backtest.bottom_n:
        ranked.loc[ranked["rank"] > len(ranked) - cfg.backtest.bottom_n, "bucket"] = "short"
    return ranked


def missed_dates(gold_dates, latest: dt.date,
                 lookback_days: int = CATCH_UP_LOOKBACK_DAYS) -> list[dt.date]:
    """Gold sessions before ``latest`` that this app has never published.

    Floored at the app's first published date, so turning catch-up on can never
    backfill history from before publishing began.
    """
    from signals.publish import published_dates
    have = published_dates(latest - dt.timedelta(days=lookback_days), latest)
    if have is None:            # publishing off / DB unreachable — say nothing, do nothing
        return []
    first = have.pop("__first__", None)
    if first is None:
        return []
    lo = max(first, latest - dt.timedelta(days=lookback_days))
    return sorted(d for d in {pd.Timestamp(x).date() for x in gold_dates}
                  if lo < d < latest and d not in have)


def catch_up(univ: pd.DataFrame, latest: dt.date, model, cfg) -> int:
    """Score and publish every missed session. Returns signals published."""
    from signals.publish import publish_safely
    todo = missed_dates(univ["date"].unique(), latest)
    if not todo:
        return 0
    log.warning("Catch-up: %d session(s) were never published: %s",
                len(todo), ", ".join(map(str, todo)))
    total = 0
    for d in todo:
        n = publish_safely(_rank(univ, pd.Timestamp(d), model, cfg), d, job="catch_up")
        log.info("Catch-up %s: published %d signals", d, n)
        total += n
    return total


def main(as_of_override: str | None = None, catch_up_only: bool = False) -> pd.DataFrame:
    cfg = load_config()
    with stage(log, "signals"):
        gold = load_gold()
        univ = apply_universe_filter(gold)
        model = load_final_model()
        latest = univ["date"].max()
        if catch_up_only:
            from signals.publish import is_enabled
            if not is_enabled():
                raise SystemExit("PUBLISH_SIGNALS is off — nothing to catch up into")
            catch_up(univ, latest.date(), model, cfg)
            return pd.DataFrame()
        as_of = pd.Timestamp(as_of_override) if as_of_override else latest
        ranked = _rank(univ, as_of, model, cfg)

    if as_of_override:
        from signals.publish import publish_safely
        n = publish_safely(ranked, as_of.date())
        log.info("Backfill %s: published %d signals (live book untouched)", as_of.date(), n)
        return ranked

    out = resolve(cfg.model.registry_dir)
    ranked.to_parquet(out / "signals_latest.parquet", index=False)
    ranked[["rank", "symbol", "score", "bucket"]].to_csv(out / "signals_latest.csv", index=False)
    log.info("Signals for %s: %d longs / %d shorts (of %d names)",
             as_of.date(), (ranked["bucket"] == "long").sum(),
             (ranked["bucket"] == "short").sum(), len(ranked))
    log.info("Top 5 longs: %s", ", ".join(ranked.head(5)["symbol"]))

    # Persist to the shared prediction database. Opt-in via PUBLISH_SIGNALS and
    # deliberately non-blocking: the CSV above is the operational artefact, and
    # a database problem must not stop a book being produced.
    from signals.publish import is_enabled, publish_safely
    publish_safely(ranked, as_of.date())

    # Only after the live book is safely written and published.
    if is_enabled():
        try:
            catch_up(univ, as_of.date(), model, cfg)
        except Exception as exc:                     # noqa: BLE001
            log.error("Catch-up failed (live book unaffected): %s", exc)

    return ranked


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--as-of", help="score and publish this past Gold date only")
    g.add_argument("--catch-up-only", action="store_true",
                   help="publish every missed session in the lookback; touch nothing else")
    a = ap.parse_args()
    main(a.as_of, a.catch_up_only)

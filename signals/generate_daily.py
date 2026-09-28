"""Daily ranked signals — score the latest tradable universe with the served model.

Produces a ranked watchlist for the most recent available Gold date and splits it into
long / short buckets (top_n / bottom_n from config). Written to registry as parquet + CSV.
This is the NEXT-phase serving path; it reuses the exact universe filter + feature set as
training, so a signal for date D equals what the backtest used for D (verifiable).

Run:  python -m signals.generate_daily
      python -m signals.generate_daily --as-of 2026-09-22   # backfill one date

``--as-of`` scores a past Gold date and ONLY publishes it to stock_predictions. It
never touches ``signals_latest.*`` — that is the live book the paper trader reads,
and a backfill overwriting it would rebalance today on a stale date's ranking. It
exists to fill sessions MDS published late (it had no catch-up before 2026-09-28).
"""
from __future__ import annotations

import pandas as pd

from core.config import load_config, resolve
from core.logging_setup import get_logger, stage
from models.dataset import apply_universe_filter, load_gold, make_xy
from models.loader import load_final_model

log = get_logger(__name__)


def main(as_of_override: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    with stage(log, "signals"):
        gold = load_gold()
        univ = apply_universe_filter(gold)
        as_of = pd.Timestamp(as_of_override) if as_of_override else univ["date"].max()
        today = univ[univ["date"] == as_of]
        if today.empty:
            raise SystemExit(f"no Gold rows for {as_of.date()} — rebuild Gold first")
        X, _, meta = make_xy(today, require_label=False)
        model = load_final_model()
        meta = meta.assign(score=model.predict(X))
        ranked = meta.sort_values("score", ascending=False).reset_index(drop=True)
        ranked["rank"] = ranked.index + 1
        ranked["bucket"] = "hold"
        ranked.loc[ranked["rank"] <= cfg.backtest.top_n, "bucket"] = "long"
        if cfg.backtest.bottom_n:
            ranked.loc[ranked["rank"] > len(ranked) - cfg.backtest.bottom_n, "bucket"] = "short"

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
    from signals.publish import publish_safely
    publish_safely(ranked, as_of.date())

    return ranked


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--as-of", help="score and publish this past Gold date only")
    main(ap.parse_args().as_of)

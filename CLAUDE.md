# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Clean-slate, **fully self-contained** cross-sectional predictor for Indian equities: ranks the
**NIFTY 500** universe daily by **5-trading-day forward return** (LightGBM `LambdaRank`), validated
with leakage-safe walk-forward and a cost-aware backtest. Do **not** import from or depend on the
sibling project `/mnt/stock_nvme_new/claude_stock_predictor` (deliberately not reused). See
`README.md` for the design paragraph and directory table — but note it **predates the MDS cutover**
and still documents `kite-backfill` / `kite-login`, a jugaad-bhavcopy Bronze, and a NIFTY 100/200
universe. Trust this file over it. This file covers what isn't obvious from a single file.

## Commands

Everything routes through the `main.py` CLI (run inside the venv: `source .venv/bin/activate`):

```bash
python main.py refdata        # constituents + sectors + PIT membership + corporate actions
python main.py gold           # MDS Silver → features + label → datalake/gold
python main.py all            # gold → train → backtest   (NO silver step — Silver is MDS's)
python main.py train [--hpo]  # walk-forward train (+ optional Optuna HPO)
python main.py backtest       # cost/tax-aware backtest → models/registry/backtest_report.json
python main.py signals        # today's ranked long/short book
python main.py paper [--force]  # paper rebalance; --force ignores the 5-session cadence
python main.py monitor        # drift / IC-decay report
```

**This project no longer calls Kite at all.** The client, the deep backfill, the daily incremental
and bronze→silver were retired to `archive/` (commit `abdbd87`) when MDS became the data layer;
`grep -r kiteconnect` over the live tree returns nothing. There is no `kite-backfill` command and
no `python -m ingest.kite_client` — `argparse` rejects the first, the second is an archived module.
Kite auth is MDS's problem now (see the Kite section below for what still matters here).

`python main.py synth` still exists but **cannot currently exercise the pipeline**: it writes
synthetic *Bronze*, and nothing consumes Bronze any more — `bronze_to_silver` is archived, so there
is no way to get synthetic data into Silver, and `build_gold` reads MDS. Treat the "full pipeline
with no real data" path as broken until a synthetic-Silver writer exists.

Tests (pytest; no config file — just run the dir). Run a single test:
```bash
python -m pytest tests/ -q
python -m pytest tests/test_pit_membership.py::test_replay_remove_closes_open_interval -q
```
`tests/synthetic_data.py` generates a fake universe. It was the "no Kite, no real data" validation
path; see the caveat above — it now stops at Bronze.

## Configuration & paths

- **Single source of truth:** `config/config.yaml` (sections: `universe, data, label, features,
  model, walkforward, backtest, concurrency, kite, logging`). Load via `core.config.load_config()`.
- `core.config.resolve(path)` resolves relative paths against the **repo root** (`ROOT`), **not the
  cwd**. Config values like `datalake/bronze` are repo-relative — this is why cron/systemd jobs must
  still work regardless of working directory. Prefer `resolve(cfg...path)` over raw paths.
- Secrets: `core.config.secret(env_name)` reads from `secrets/.env`, loaded with `override=True` so
  the project's `.env` **wins over any stale `KITE_*` exported in the shell/bashrc**.

## Data architecture (medallion) & the one data-safety invariant

**Bronze and Silver are MDS's, not this project's.** The live flow is
`MDS silver.v_equity_ohlcv_published → core/mds_source.read_silver() → Gold (features + 5-day
forward-return label)`. Only Gold is written here, Hive-partitioned under `datalake/` (gitignored,
regenerable) via `core.io.write_partitioned`. `datalake/bronze` and `datalake/silver` still exist on
disk but are **frozen leftovers of the retired local lake** — nothing writes them and only the
`USE_MDS_SILVER=0` branch of `features/assembler.py` reads Silver, which is why that branch is now
effectively dead (no live code can regenerate it).

**⚠️ `write_partitioned` OVERWRITES each touched `dt=` partition wholesale.** Therefore you must
only ever write the **full universe** for a given date; writing a *subset* of symbols wipes the
others out of those date-partitions. `build_gold` is the only live writer and is safe because it
always writes the whole panel MDS returned. The historical subset-writers that made this rule
load-bearing (`kite_backfill`, `backfill_losers`, `daily_incremental`) now live in `archive/` —
the rule still binds any new writer.

The mirror-image hazard: a date that **disappears** from the source is never overwritten, so its
partition lingers frozen at whatever the last build that still had it produced. `build_gold` now
calls `core.io.prune_stale_partitions`, which drops `dt=` partitions inside the written range that
the write did not touch (scoped to that range, so a narrow rebuild can't delete history). This is
not theoretical: the MDS cutover briefly emitted `2026-01-15` and `2026-05-01` — both NSE holidays,
absent from MDS today — carrying `SYMBOL.NS` rows. 265 survived the universe filter into training,
and each phantom session shifted every later date in the backtest's 5-session rebalance grid.

## Point-in-time membership & survivorship (correctness-critical)

The tradable universe on a date must be who was *actually* in the index then. `is_member` is tagged
per (date, symbol) in Silver from `config.universe.pit_membership_csv`, and
`models.dataset.apply_universe_filter` filters Gold on it.

**Every universe path is per-index and derives from `config.universe.index`** — the membership CSV,
the reconstitution-events CSV, the Wayback snapshot cache, the constituent-list URL, and the
snapshot plausibility floor (75% of nominal size, not a literal `>= 150`). This is not tidiness:
each one, left pinned, widens the *config* while the *data* stays on the old index, and every
symptom is silent. `core/mds_source.py` likewise takes its `index_name` from config rather than a
literal default, and fails loud if `dim.index_membership` holds no intervals for it — that error
otherwise surfaces as "is day_ready published?", pointing at the daily pipeline for what is really
a reference-data gap. `tests/test_pit_membership.py` guards all of it.

`ingest.reference_data.build_pit_membership()` builds that CSV in three layers:
**seed (current constituents) → replay `config.universe.reconstitution_events_csv` (validated
add/remove) → listing-bound clamp** (a symbol can't be a member before its first bar).
**The clamp's bounds come from MDS Silver** (`_listing_bounds_from_mds`), not the retired local
Bronze lake — Bronze only ever held the NIFTY200 backfill, so at 500 names it would have clamped
the old names and silently skipped the ~400 new ones, which is worse than not clamping at all.
`ingest/wayback_membership.py` sources real historical composition from Wayback snapshots of the
constituent CSV and writes reconstitution events. `all_symbols_ever()` (incl. delisted losers) is
the backfill target set. Read `config/RESIDUAL_BIAS.md` before touching anything survivorship-
related — it is the honest ledger of what's corrected, what's a lower bound, and why. **The
NIFTY500 widening re-opened one gap that entry had closed:** 63 reinstated losers (the 2019–21 PSU
bank mergers, JETAIRWAYS, IL&FSTRANS …) have no bars in MDS at all, so they cannot enter the
backtest — and they are the worst-outcome names, so their absence biases results optimistically.
At NIFTY200 that number was zero.

**MDS is downstream of this repo for membership.** `dim.index_membership` is imported from the CSV
built here, per index:
```bash
python -m ingest.wayback_membership          # snapshots → events → membership CSV
cd ../marketdata && .venv/bin/python -m mds.ingest.reference --only membership --index NIFTY500
```

## Training measures; promotion deploys. They are not the same act.

`models/train.py` used to write its fitted model straight into
`models/registry/final_model/` — the exact directory `models/loader.py` serves to
`signals.generate_daily` and `execution.paper_broker`. **Every training run was therefore a
deployment**, with no comparison against the incumbent and no record that anything had changed.

That is not a hypothetical. On **2026-08-26** a run against the (uncommitted, never gated) NIFTY500
universe switch replaced the promoted baseline in place, and the paper book traded it for four
sessions:

| | `mds-2026-08-19` (gated) | installed 2026-08-26 |
|---|---|---|
| OOS mean IC | **0.0211** (t 6.41) | **0.0137** (t 4.54) |
| L/S Sharpe | 0.961 | 0.447 |
| max drawdown | −0.252 | −0.403 |
| avg turnover | 0.634 | 0.751 |
| negative-IC years | 2 | 3 (2018, 2019, **2025**) |

`docs/baseline_reference.json` had already written down the rule that run broke — *"gate on OOS rank
IC, and IC by year"* — but the rule lived in prose, so nothing enforced it.

**The flow now:**

```bash
python main.py train      # → models/registry/candidate_model/  (nothing is deployed)
python main.py promote    # gate vs docs/baseline_reference.json, then install
python main.py promote --force   # deliberate override, recorded as forced
```

`main.py all` runs gold → train → backtest and **still does not promote**. Thresholds live in
`config.yaml` under `promotion:`; they are **relative to the baseline**, never absolute, because an
absolute IC floor goes stale the moment the universe or label changes and then passes everything
while reading as diligence. `promote` moves the incumbent to `previous_model/` (rollback is one
directory swap) and writes `final_model/promoted.json` — without which "which model traded on
2026-08-27?" has no answer.

Run against the 08-26 candidate, the gate fails all four checks: IC ratio 65% (floor 85%), t 4.54
(floor 5.0), 2025 IC Δ−0.0338 (tolerance ±0.008), and 3 negative-IC years against the baseline's 2.

**The drift monitor was blind to this by construction.** `monitoring/drift.ic_decay` compared recent
IC against the mean of whatever `oos_predictions.parquet` currently held — i.e. the new model's own
training IC. After 08-26 it reported `historical_mean_ic = 0.0137, edge_decayed = false`: the
number it measured against had moved with the thing it was measuring. It now reads the baseline from
`docs/baseline_reference.json`, reports `below_promotion_gate`, and names the serving model from
`promoted.json` rather than describing the latest measurement as if it were live.

**One casualty worth knowing.** That run also overwrote `models/registry/oos_predictions.parquet`,
which is gitignored. The baseline's OOS predictions are gone — only its summary survives in
`docs/baseline_reference.json` — so any analysis needing them (a cost sweep, a phase study) has to
retrain first. Snapshot the registry before a retrain, or accept that measurement is not repeatable.

### `universe.index` alone does not change what trades

`is_member` is **baked into the Gold panel at build time**. `models/dataset.apply_universe_filter`
reads that column, so editing `universe.index` changes nothing until `build_gold` has rerun. Between
the config edit and the next Gold build, a NIFTY200-trained model happily ranks a NIFTY500 book:
observed directly on 2026-09-01, where `signals` emitted **454 names against a 310-symbol NIFTY200
membership**. Always `python main.py gold` after switching the universe, before `signals` or `paper`.

### `signals.publish` retracts, and it did not used to

The publish loop is a per-symbol upsert, so a symbol that *leaves* the book was never touched — it
stayed behind, still flagged actionable, from whatever run last emitted it. Shrinking the universe
therefore produced a date holding two models' opinions at once: 2026-08-31 briefly carried 186 rows
from the NIFTY200 baseline alongside 268 left by the NIFTY500 run. `publish()` now marks same-date
signals absent from the current book `is_actionable = false` in the same transaction —
**retracted, not deleted**, because that is the flag `common.v_signal_agreement` filters on and the
withdrawal is itself worth keeping.

### Missed sessions are caught up, not lost

`generate_daily` used to score only the newest Gold date, so whenever MDS published two sessions in
one run (a lost 07:00 slot, or Diwali week's Muhurat Sunday) the older one never got a book —
2026-10-29, 11-06 and 11-12 were all missing. After the live book is written and published, every
Gold session in the last `CATCH_UP_LOOKBACK_DAYS` (21) that this app never published is now scored
and published the `--as-of` way (`meta.prediction_run.job = 'catch_up'`), floored at the first date
ever published. It is fail-soft and runs after the rebalance, so it cannot touch `signals_latest.*`
or the paper book. `python -m signals.generate_daily --catch-up-only` does just that step. A
caught-up date is scored by the model serving *now* — the same one, unless a promotion landed inside
the window.

## Leakage safety (do not break)

`validation/walkforward.py` `make_folds` enforces **purge + embargo**: train ends `embargo_days`
before each test window, and embargo is auto-bumped to `horizon+1` if configured too small. Any
change to feature timing, label horizon, or fold construction must preserve "no train label matures
into the test window." This is the model's core correctness property.

## Kite: what's left here (almost nothing)

This project holds no Kite session, no rate limiter and no token handling — all of it moved to MDS
and its broker. The two things that still matter:

- **Don't reintroduce a Kite call.** The account is shared and the instruments dump trips an
  *account-level* block that makes every other consumer's ingest finish instantly with `ok=0`. If
  you need market data, extend `core/mds_source.py`; if MDS lacks the endpoint, add it there.
- **Freshness is a wait, not a fetch.** `core.mds_source.wait_for_day_ready()` blocks until MDS
  publishes the session, which is what makes dropping the local pull safe — the reason to keep an
  independent refresh was never the data, it was not knowing when the shared data was ready. A
  failed MDS run now *blocks* the rebalance instead of silently rebalancing on stale Gold.

The token itself is still auto-refreshed by the sibling `kitePoc` (Playwright+TOTP, 06:30 cron) into
`secrets/access_token.txt` via a systemd `--user` path watcher — but nothing in this repo reads it.

## Concurrency

`core.parallel`: `io_map` = rate-limited **thread pool** for I/O-bound multi-stock fetches;
`cpu_map` = **process pool** for per-symbol feature builds / walk-forward folds. Inference is a
single vectorized batch over the whole universe — never a per-stock loop. RAM is the binding host
constraint (~30GB) — avoid loading all partitions into one frame when a scan or per-partition pass
works.

## Operational notes

- `orchestration/daily_paper.py` is the unattended daily driver (cron, weekdays **07:45 IST**):
  `wait_for_day_ready` → `build_gold` → paper rebalance → publish signals → drift → status. It
  **skips the refresh and rebalances on existing Gold** if MDS has not published, rather than
  crashing. There is no Kite refresh and no loser top-up in the chain any more (a stale comment in
  the file still describes the top-up; `backfill_losers` is archived), and the file's own docstring
  still claims a ~18:30 cron — the crontab says 07:45, which is what actually runs.
- **The paper book steps daily but trades only every `label.horizon_days` (5) sessions.** The
  driver runs every weekday; `execution.paper_broker.rebalance()` marks to market on each of
  those runs and generates orders only when the cadence is due, matching
  `backtest.engine._rebalance_dates` (non-overlapping, `horizon`-spaced). They must stay on the
  same clock — daily trading against a 5-day label pays the ~29% round trip five times per
  holding period, which is what put the book 2.2% of NAV into costs by 2026-08-21. Override the
  cadence with `backtest.rebalance_every_days`; force one step with `python main.py paper
  --force`. The kill switch is evaluated every session and overrides the cadence. History rows
  carry `rebalanced: true|false`; rows predating the gate have no key and count as trades.
- Backtest/model artifacts land in `models/registry/` (gitignored). `config/*.csv` (constituents,
  membership, reconstitution events, corporate actions) **are** tracked — they're inputs, not data.
- **`docs/baseline_reference.json` is the promotion gate, and no code reads it** — it is a
  deliberate human record: `baseline_id`, what it supersedes, the gate metric, the OOS summary, and
  a `live_confirmation` stamped only after a real unattended run. A model is not "promoted" because
  a backtest improved; it is promoted when a new baseline is cut here and confirmed live. The
  current one is `mds-2026-08-19`. **Gate on IC, not Sharpe** — a universe or data change moves
  Sharpe for reasons unrelated to model quality, which is exactly why the MDS cutover was gated
  this way.
- `models/registry/run_manifest.json` snapshots the full config plus a `config_hash` on every
  training run — that is how you tell which universe and cost model produced an artifact.
- Python here is externally-managed (PEP 668): use the repo `.venv`, or
  `pip install --user --break-system-packages`.

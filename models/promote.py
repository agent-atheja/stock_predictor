"""The promotion gate — training measures, promotion deploys, and they are not the same act.

`models/train.py` used to write its fitted model straight into
``models/registry/final_model/``, which is precisely what ``models/loader.py``
serves to ``signals.generate_daily`` and ``execution.paper_broker``. So every
training run was a deployment: no comparison against the incumbent, no record of
a decision, no way to say afterwards which model had been trading on a given day.

That is not hypothetical. On 2026-08-26 a run against the widened NIFTY500
universe replaced the gated baseline in place:

    baseline  mds-2026-08-19   OOS IC 0.0211  t 6.41   L/S Sharpe 0.961  maxDD -0.252
    installed 2026-08-26       OOS IC 0.0137  t 4.54   L/S Sharpe 0.447  maxDD -0.403

`docs/baseline_reference.json` had already written down the rule that run broke —
"gate on OOS rank IC, and IC by year" — but the rule lived only in prose, so
nothing enforced it. This module is that rule as code.

**The gate is deliberately relative, not absolute.** Every threshold is measured
against the reference the incumbent was promoted under, because an absolute IC
floor goes stale the moment the universe, the label or the panel changes, and a
stale floor is worse than none: it passes everything and reads as diligence.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from core.config import load_config, resolve
from core.logging_setup import get_logger

log = get_logger(__name__)

CANDIDATE_DIR = "candidate_model"
LIVE_DIR = "final_model"
PREVIOUS_DIR = "previous_model"


@dataclass
class Check:
    name: str
    passed: bool
    detail: str

    def __str__(self) -> str:
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.name:26} {self.detail}"


def _ic_by_year(report: dict) -> dict[str, float]:
    """IC-by-year out of a backtest report, whichever book carries it."""
    for book in ("strategy_long_short", "strategy_long_only"):
        blk = report.get(book) or {}
        if "ic_by_year" in blk:
            return {str(k): float(v) for k, v in blk["ic_by_year"].items()}
    return {}


def evaluate(candidate: dict, candidate_report: dict, baseline: dict) -> list[Check]:
    """Compare a candidate's OOS summary against the promoted baseline.

    ``candidate`` is ``registry/metrics.json``; ``candidate_report`` is
    ``registry/backtest_report.json`` (for IC by year); ``baseline`` is the
    parsed ``docs/baseline_reference.json``.
    """
    g = load_config().promotion
    base_oos = baseline.get("oos_summary", {})
    base_ic = float(base_oos.get("mean_ic", 0.0))
    cand_ic = float(candidate.get("mean_ic", 0.0))
    cand_t = float(candidate.get("ic_tstat", 0.0))

    checks = [
        Check("mean_ic_vs_baseline",
              base_ic > 0 and cand_ic >= base_ic * g.min_mean_ic_ratio,
              f"{cand_ic:.4f} vs baseline {base_ic:.4f} "
              f"({cand_ic / base_ic if base_ic else float('nan'):.0%}, "
              f"floor {g.min_mean_ic_ratio:.0%})"),
        Check("ic_tstat", cand_t >= g.min_ic_tstat,
              f"{cand_t:.2f} (floor {g.min_ic_tstat})"),
    ]

    base_years = _ic_by_year(baseline.get("metrics", {}))
    cand_years = _ic_by_year(candidate_report)
    if base_years and cand_years:
        shared = sorted(set(base_years) & set(cand_years))
        deltas = {y: cand_years[y] - base_years[y] for y in shared}
        worst = max(deltas, key=lambda y: abs(deltas[y])) if deltas else None
        checks.append(Check(
            "ic_by_year_delta",
            all(abs(d) <= g.max_ic_by_year_delta for d in deltas.values()),
            f"worst {worst} Δ{deltas[worst]:+.4f} (tol ±{g.max_ic_by_year_delta})"
            if worst else "no shared years",
        ))

        base_neg = sum(1 for v in base_years.values() if v < 0)
        cand_neg = sum(1 for v in cand_years.values() if v < 0)
        checks.append(Check(
            "negative_ic_years",
            cand_neg - base_neg <= g.max_extra_negative_ic_years,
            f"{cand_neg} vs baseline {base_neg} "
            f"({', '.join(y for y, v in sorted(cand_years.items()) if v < 0) or 'none'})",
        ))
    else:
        # Silence here would read as a pass. It is not one: an unmeasurable gate
        # is a failed gate, and --force is the way past it.
        checks.append(Check("ic_by_year_delta", False,
                            "missing ic_by_year on the candidate or the baseline"))

    return checks


def promote(force: bool = False) -> int:
    """Install the candidate model as the live one, if it clears the gate.

    The incumbent is moved to ``previous_model/`` rather than overwritten, so a
    bad promotion is one command to undo. ``final_model/promoted.json`` records
    what was installed and on what evidence — without it, "which model traded on
    2026-08-27?" has no answer.
    """
    cfg = load_config()
    reg = resolve(cfg.model.registry_dir)
    cand_dir, live_dir = reg / CANDIDATE_DIR, reg / LIVE_DIR

    if not (cand_dir / "model.joblib").exists():
        log.error("no candidate at %s — run `python main.py train` first", cand_dir)
        return 2

    metrics_path, report_path = reg / "metrics.json", reg / "backtest_report.json"
    if not metrics_path.exists():
        log.error("no metrics.json — the candidate has no measurement to gate on")
        return 2
    candidate = json.loads(metrics_path.read_text())
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    baseline_path = resolve(cfg.promotion.baseline_reference)
    baseline = json.loads(Path(baseline_path).read_text())

    checks = evaluate(candidate, report, baseline)
    log.info("── promotion gate vs %s ──", baseline.get("baseline_id", baseline_path))
    for c in checks:
        (log.info if c.passed else log.error)("  %s", c)

    if not all(c.passed for c in checks):
        if not force:
            log.error("REFUSING to promote — %d of %d checks failed. The incumbent keeps "
                      "trading. Override deliberately with `python main.py promote --force`.",
                      sum(not c.passed for c in checks), len(checks))
            return 1
        log.warning("gate FAILED but --force given — promoting anyway, on the operator's head")

    if live_dir.exists():
        prev = reg / PREVIOUS_DIR
        shutil.rmtree(prev, ignore_errors=True)
        shutil.move(str(live_dir), str(prev))
        log.info("incumbent moved to %s (rollback: swap it back)", prev)

    shutil.copytree(cand_dir, live_dir)
    (live_dir / "promoted.json").write_text(json.dumps({
        "promoted_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "against_baseline": baseline.get("baseline_id"),
        "forced": bool(force) and not all(c.passed for c in checks),
        "universe": cfg.universe.index,
        "oos_summary": candidate,
        "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
    }, indent=2, default=str))
    log.info("PROMOTED %s -> %s", cand_dir, live_dir)
    return 0

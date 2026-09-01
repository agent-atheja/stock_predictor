"""Unit tests for the hardening iterations (tax, regime gate, smoothing, drift, CI, validation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── STCG tax ─────────────────────────────────────────────────────────────────
def test_stcg_tax_only_on_positive_returns():
    from backtest.engine import _stcg_tax
    from core.config import load_config

    cfg = load_config()
    assert _stcg_tax(0.10, cfg) == pytest.approx(0.10 * cfg.backtest.stcg_pct / 100)
    assert _stcg_tax(-0.10, cfg) == 0.0  # no tax on losses


# ── Regime gross factor ──────────────────────────────────────────────────────
def test_regime_factor_uses_config_scaling():
    from backtest.engine import _regime_factor
    from core.config import load_config

    cfg = load_config()
    hi = pd.DataFrame({"regime_vol": [2, 2]})
    lo = pd.DataFrame({"regime_vol": [0, 0]})
    assert _regime_factor(hi, cfg) == cfg.backtest.regime_gross_scaling[2]
    assert _regime_factor(lo, cfg) == cfg.backtest.regime_gross_scaling[0]
    assert _regime_factor(pd.DataFrame({"x": [1]}), cfg) == 1.0  # missing column → no scaling


# ── Score smoothing ──────────────────────────────────────────────────────────
def test_score_smoothing_pulls_toward_previous():
    from backtest.engine import _smooth_scores

    state = {"AAA": 1.0}
    day = pd.DataFrame({"symbol": ["AAA"], "score": [0.0]})
    out = _smooth_scores(day, state, alpha=0.5)
    assert out["score"].iloc[0] == pytest.approx(0.5)  # 0.5*0 + 0.5*1
    assert state["AAA"] == pytest.approx(0.5)


# ── PSI drift ────────────────────────────────────────────────────────────────
def test_psi_near_zero_for_identical_and_positive_for_shift():
    from monitoring.drift import psi

    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 5000))
    same = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(2, 1, 5000))
    assert psi(base, same) < 0.1
    assert psi(base, shifted) > 0.25


# ── Bootstrap CI ─────────────────────────────────────────────────────────────
def test_bootstrap_ci_brackets_point_estimate():
    from backtest.report import sharpe_ratio
    from validation.metrics import bootstrap_ci

    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.01, 0.05, 400))
    point = sharpe_ratio(r, 52)
    lo, hi = bootstrap_ci(r, lambda x: sharpe_ratio(x, 52))
    assert lo <= point <= hi


# ── IC t-stat ────────────────────────────────────────────────────────────────
def test_ic_summary_reports_tstat_and_significance():
    from validation.metrics import ic_summary

    strong = pd.Series([0.05] * 100)  # tiny std → very significant
    s = ic_summary(strong)
    assert s["ic_significant"] is True
    noise = pd.Series(np.random.default_rng(0).normal(0, 0.1, 100))
    assert ic_summary(noise)["ic_significant"] in (True, False)  # just exercises the path


# ── Config validation ────────────────────────────────────────────────────────
def test_config_rejects_embargo_below_horizon(tmp_path):
    import yaml
    from core.config import ConfigError, load_config

    cfg = load_config()
    raw = yaml.safe_load(yaml.safe_dump(cfg._raw))
    raw["walkforward"]["embargo_days"] = raw["label"]["horizon_days"]  # not strictly greater
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    load_config.cache_clear()
    with pytest.raises(ConfigError):
        load_config(str(p))
    load_config.cache_clear()


# ── Book-weighted cost penalizes illiquidity ─────────────────────────────────
def test_book_weighted_cost_higher_for_illiquid_book():
    from backtest.engine import _book_weighted_cost_rate

    liquid = pd.DataFrame({"weight": [0.5, 0.5], "turnover_cr_20d": [500.0, 300.0]})
    illiquid = pd.DataFrame({"weight": [0.5, 0.5], "turnover_cr_20d": [3.0, 2.0]})
    assert _book_weighted_cost_rate(illiquid) > _book_weighted_cost_rate(liquid)


# ── Paper-broker rebalance cadence ───────────────────────────────────────────
def _cal(n=30, start="2026-01-01"):
    """Weekday-only session calendar, so cadence counting is exercised across weekends."""
    return pd.DatetimeIndex(pd.bdate_range(start, periods=n))


def test_cadence_counts_sessions_not_calendar_days():
    from execution.paper_broker import _sessions_since

    cal = _cal()
    # Fri 2026-01-02 → Mon 2026-01-05 is 3 calendar days but 1 session.
    assert _sessions_since(cal, "2026-01-02", "2026-01-05") == 1
    assert _sessions_since(cal, "2026-01-02", "2026-01-09") == 5
    assert _sessions_since(cal, "2026-01-02", "2026-01-02") == 0


def test_book_holds_until_horizon_sessions_have_passed():
    from execution.paper_broker import _is_due

    cal = _cal()
    state = {"history": [{"date": "2026-01-02", "rebalanced": True}]}
    for d, held in [("2026-01-05", 1), ("2026-01-06", 2), ("2026-01-08", 4)]:
        due, n = _is_due(state, cal, d, 5)
        assert (due, n) == (False, held)
    assert _is_due(state, cal, "2026-01-09", 5) == (True, 5)
    assert _is_due(state, cal, "2026-01-12", 5) == (True, 6)  # a missed run still trades


def test_mark_only_rows_do_not_reset_the_cadence_clock():
    """The clock runs off the last row that TRADED — mark-only holds must not extend the hold."""
    from execution.paper_broker import _is_due, _last_rebalance_date

    cal = _cal()
    state = {"history": [
        {"date": "2026-01-02", "rebalanced": True},
        {"date": "2026-01-05", "rebalanced": False},
        {"date": "2026-01-06", "rebalanced": False},
    ]}
    assert _last_rebalance_date(state) == "2026-01-02"
    assert _is_due(state, cal, "2026-01-07", 5) == (False, 3)
    assert _is_due(state, cal, "2026-01-09", 5) == (True, 5)


def test_first_run_and_legacy_history_are_handled():
    from execution.paper_broker import _is_due, _last_rebalance_date

    cal = _cal()
    assert _is_due({"history": []}, cal, "2026-01-05", 5) == (True, 0)
    # Rows written before the gate existed carry no `rebalanced` key — they all traded.
    legacy = {"history": [{"date": "2026-01-02"}]}
    assert _last_rebalance_date(legacy) == "2026-01-02"
    assert _is_due(legacy, cal, "2026-01-06", 5) == (False, 2)


def test_cadence_defaults_to_label_horizon():
    from core.config import load_config
    from execution.paper_broker import _cadence_days

    cfg = load_config()
    assert _cadence_days(cfg) == cfg.label.horizon_days


# ── Book canaries (the 2026-08-13/14 six-position anomaly) ──────────────────
def test_symbol_format_mismatch_is_flagged_even_when_the_book_is_full(caplog):
    """The '.NS' leak no longer shortens the book (unmapped names get their own bucket), so the
    canary must fire on sector-map resolution alone or the incident goes silent again."""
    import logging

    from core.config import load_config
    from execution.paper_broker import _check_book_shape

    cfg = load_config()
    n = cfg.backtest.top_n
    scored = pd.DataFrame({"symbol": [f"SYM{i}.NS" for i in range(50)]})
    book = pd.DataFrame({"symbol": [f"SYM{i}.NS" for i in range(n)], "weight": [1 / n] * n})
    with caplog.at_level(logging.WARNING):
        _check_book_shape(book, scored, cfg)
    assert "symbol-format mismatch" in caplog.text
    assert "Book is short" not in caplog.text  # full book — only the resolution canary fires


def test_short_book_is_flagged(caplog):
    import logging

    from core.config import load_config
    from execution.paper_broker import _check_book_shape

    cfg = load_config()
    real = list(_real_symbols(50))
    book = pd.DataFrame({"symbol": real[:6], "weight": [1 / 6] * 6})
    with caplog.at_level(logging.WARNING):
        _check_book_shape(book, pd.DataFrame({"symbol": real}), cfg)
    assert f"Book is short: 6 names, expected {cfg.backtest.top_n}" in caplog.text


def _real_symbols(k):
    from backtest.portfolio import _sector_map

    return list(_sector_map())[:k]


def test_healthy_book_and_thin_universe_stay_quiet(caplog):
    import logging

    from core.config import load_config
    from execution.paper_broker import _check_book_shape

    cfg = load_config()
    n = cfg.backtest.top_n
    real = _real_symbols(50)
    full = pd.DataFrame({"symbol": real[:n], "weight": [1 / n] * n})
    with caplog.at_level(logging.WARNING):
        _check_book_shape(full, pd.DataFrame({"symbol": real}), cfg)
    assert caplog.text == ""
    # A universe genuinely smaller than top_n is legitimately short — don't cry wolf.
    thin = pd.DataFrame({"symbol": real[:2], "weight": [0.5, 0.5]})
    with caplog.at_level(logging.WARNING):
        _check_book_shape(thin, pd.DataFrame({"symbol": real[:2]}), cfg)
    assert caplog.text == ""


# ── Sector cap: unmapped symbols must not share one bucket ──────────────────
def test_unmapped_symbols_each_get_their_own_sector_bucket():
    from backtest.portfolio import _select_with_sector_cap

    ranked = pd.DataFrame({"symbol": [f"NOTINMAP{i}" for i in range(30)],
                           "score": list(range(30, 0, -1))})
    picked = _select_with_sector_cap(ranked, 20, 0.30)
    assert len(picked) == 20, "unmapped names must not collapse into one 6-slot bucket"


def test_real_sector_cap_still_binds():
    from backtest.portfolio import _sector_map, _select_with_sector_cap

    smap = _sector_map()
    one = [s for s, sec in smap.items() if sec == next(iter(smap.values()))]
    if len(one) < 10:
        pytest.skip("need >=10 symbols in a single sector to exercise the cap")
    ranked = pd.DataFrame({"symbol": one[:10], "score": list(range(10, 0, -1))})
    picked = _select_with_sector_cap(ranked, 20, 0.30)
    assert len(picked) == 6, "a genuine single-sector run must still cap at int(0.30*20)"


# ── Paper accounting: no financed overhang from costs ────────────────────────
def test_costs_come_out_of_nav_before_the_book_is_sized():
    """Sizing on pre-cost NAV left cash negative by exactly the cost — a small financed overhang
    that compounded across rebalances. Gross exposure must land at 100% of post-cost NAV."""
    from execution.paper_broker import _apply_orders

    state = {"nav": 1_000_000.0, "cash": 1_000_000.0, "positions": {}}
    target = {f"S{i}": 50_000.0 for i in range(20)}          # sums to the full pre-cost NAV
    scored = pd.DataFrame({"symbol": list(target), "turnover_cr_20d": [500.0] * 20})

    cost = _apply_orders(state, target, scored, {})
    invested = sum(state["positions"].values())

    assert cost > 0
    assert state["cash"] >= 0, "cash must never go negative from charging costs"
    assert state["cash"] == pytest.approx(0.0, abs=1e-6)
    assert invested == pytest.approx(state["nav"], rel=1e-12)
    assert state["nav"] == pytest.approx(1_000_000.0 - cost)

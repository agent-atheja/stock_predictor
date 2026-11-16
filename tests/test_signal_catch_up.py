"""Catch-up publishes sessions MDS delivered together; it must never invent or re-publish."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from signals import generate_daily as gd

D = dt.date
GOLD = pd.to_datetime(["2026-10-28", "2026-10-29", "2026-11-05", "2026-11-06",
                       "2026-11-08", "2026-11-12", "2026-11-13"]).values


def _have(dates, first):
    out = {d: True for d in dates}
    out["__first__"] = first
    return lambda start, end: dict(out)


def test_finds_only_unpublished_sessions_before_latest(monkeypatch):
    monkeypatch.setattr("signals.publish.published_dates",
                        _have([D(2026, 10, 28), D(2026, 11, 5), D(2026, 11, 8), D(2026, 11, 13)],
                              D(2026, 8, 14)))
    assert gd.missed_dates(GOLD, D(2026, 11, 13)) == [D(2026, 10, 29), D(2026, 11, 6),
                                                      D(2026, 11, 12)]


def test_never_backfills_before_the_first_publish(monkeypatch):
    monkeypatch.setattr("signals.publish.published_dates", _have([D(2026, 11, 13)], D(2026, 11, 13)))
    assert gd.missed_dates(GOLD, D(2026, 11, 13)) == []


def test_unknown_state_means_do_nothing(monkeypatch):
    """DB unreachable must not read as 'every date is missing'."""
    monkeypatch.setattr("signals.publish.published_dates", lambda s, e: None)
    assert gd.missed_dates(GOLD, D(2026, 11, 13)) == []


def test_lookback_bounds_the_window(monkeypatch):
    monkeypatch.setattr("signals.publish.published_dates", _have([], D(2020, 1, 1)))
    assert gd.missed_dates(GOLD, D(2026, 11, 13), lookback_days=2) == [D(2026, 11, 12)]

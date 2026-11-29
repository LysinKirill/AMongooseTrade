"""Unit tests for the candle quality audit (synthetic defects)."""

from datetime import date, datetime, time

import pytest

from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.TimeFrame import TimeFrame
from ml.data.moex_calendar import is_trading_day, load_derived_holidays
from ml.data.quality import audit_candles, derive_holidays


def good_day(day: date) -> list[Candle]:
    """Nine complete hourly candles for one trading day (07:00..15:00 UTC)."""
    return [
        Candle(open=100.0, high=101.0, low=99.0, close=100.5, volume=1000,
               timestamp=datetime.combine(day, time(hour=h)))
        for h in range(7, 16)
    ]


@pytest.mark.unit
class TestAuditCandles:
    def test_clean_series_has_no_defects(self):
        candles = good_day(date(2024, 1, 9))
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert not report.has_defects
        assert report.total == 9
        assert report.first == datetime(2024, 1, 9, 7, 0)
        assert report.last == datetime(2024, 1, 9, 15, 0)

    def test_empty_series(self):
        report = audit_candles("uid", TimeFrame.ONE_HOUR, [])
        assert report.total == 0 and not report.has_defects

    def test_detects_duplicates(self):
        candles = good_day(date(2024, 1, 9))
        duplicated = candles + [candles[3]]
        report = audit_candles("uid", TimeFrame.ONE_HOUR, duplicated)
        assert report.duplicates == [datetime(2024, 1, 9, 10, 0)]

    def test_detects_zero_volume(self):
        candles = good_day(date(2024, 1, 9))
        zero = candles[2]
        candles[2] = Candle(open=100.0, high=101.0, low=99.0, close=100.5,
                            volume=0, timestamp=zero.timestamp)
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.zero_volume == [datetime(2024, 1, 9, 9, 0)]

    def test_detects_high_below_low(self):
        candles = good_day(date(2024, 1, 9))
        bad = candles[1]
        candles[1] = Candle(open=100.0, high=98.0, low=99.0, close=100.5,
                            volume=10, timestamp=bad.timestamp)
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.high_below_low == [datetime(2024, 1, 9, 8, 0)]

    def test_detects_close_outside_low_high(self):
        candles = good_day(date(2024, 1, 9))
        bad = candles[1]
        candles[1] = Candle(open=100.0, high=101.0, low=99.0, close=105.0,
                            volume=10, timestamp=bad.timestamp)
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.high_below_low == [datetime(2024, 1, 9, 8, 0)]

    def test_detects_missing_hour_against_calendar(self):
        candles = good_day(date(2024, 1, 9))
        del candles[4]  # drop 11:00 UTC
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.missing_hours == [datetime(2024, 1, 9, 11, 0)]

    def test_gap_across_holiday_is_not_reported(self):
        # two adjacent trading days with the holiday (June 12) in between:
        # June 11 last candle and June 13 first candle must not produce gaps
        candles = good_day(date(2024, 6, 11)) + good_day(date(2024, 6, 13))
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.missing_hours == []

    def test_truncated_day_reports_only_session_hours_missing(self):
        # day cut short at 14:00 (15:00 missing), next trading day present:
        # the missing in-session hour is reported; evening/night hours and
        # the weekend in between are never expected
        candles = good_day(date(2024, 1, 9))[:8] + good_day(date(2024, 1, 10))[:1]
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.missing_hours == [datetime(2024, 1, 9, 15, 0)]

    def test_weekend_candles_not_used_for_expectation(self):
        # a candle stored on Saturday: expectation window starts there but
        # Saturday has no sessions, so no missing hours
        candles = good_day(date(2024, 1, 13))
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles)
        assert report.missing_hours == []

    def test_to_dict_serialisable(self):
        candles = good_day(date(2024, 1, 9))
        report = audit_candles("uid", TimeFrame.ONE_HOUR, candles, checked_at=datetime(2024, 1, 10))
        d = report.to_dict()
        assert d["instrument_id"] == "uid"
        assert d["total"] == 9
        assert d["missing_hours"] == []


@pytest.mark.unit
class TestDeriveHolidays:
    def test_weekdays_without_candles_are_holidays(self):
        # 2024-11-07 (Thu) had no trading, 2024-11-06 and 2024-11-08 did
        active = {date(2024, 11, 6), date(2024, 11, 8)}
        assert derive_holidays(active, date(2024, 11, 4), date(2024, 11, 8)) == [
            date(2024, 11, 4),  # Monday: no candles
            date(2024, 11, 5),  # Tuesday: no candles
            date(2024, 11, 7),  # Thursday holiday
        ]

    def test_weekends_never_derived(self):
        active = {date(2024, 1, 9)}  # only Tuesday
        assert derive_holidays(active, date(2024, 1, 6), date(2024, 1, 14)) == [
            date(2024, 1, 8), date(2024, 1, 10),
            date(2024, 1, 11), date(2024, 1, 12),
        ]

    def test_load_derived_holidays(self, tmp_path):
        p = tmp_path / "holidays.json"
        p.write_text('{"holidays": ["2026-01-01", "2026-01-02"]}')
        assert load_derived_holidays(str(p)) == {date(2026, 1, 1), date(2026, 1, 2)}

    def test_is_trading_day_excludes_derived(self, tmp_path, monkeypatch):
        import ml.data.moex_calendar as cal
        p = tmp_path / "holidays.json"
        p.write_text('{"holidays": ["2026-03-02"]}')
        monkeypatch.setattr(cal, '_derived_holidays', None)
        monkeypatch.setenv('MOEX_DERIVED_HOLIDAYS', str(p))
        try:
            assert not is_trading_day(date(2026, 3, 2))   # Monday, derived holiday
            assert is_trading_day(date(2026, 3, 3))       # Tuesday, trading
        finally:
            cal._derived_holidays = None

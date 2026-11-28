"""Unit tests for the candle quality audit (synthetic defects)."""

from datetime import date, datetime, time

import pytest

from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.TimeFrame import TimeFrame
from ml.data.quality import audit_candles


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

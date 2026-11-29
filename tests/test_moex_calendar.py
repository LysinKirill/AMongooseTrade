from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from ml.data.MoexTradingWindowManager import MoexTradingWindowManager
from ml.data.moex_calendar import (
    expected_hourly_candle_starts,
    is_trading_day,
    is_trading_time_utc,
    to_msk,
    trading_sessions_between_utc,
)

MSK = ZoneInfo("Europe/Moscow")


@pytest.mark.unit
class TestTradingDay:
    def test_regular_weekday_is_trading(self):
        assert is_trading_day(date(2024, 1, 9))  # Tuesday

    def test_saturday_not_trading(self):
        assert not is_trading_day(date(2024, 1, 13))

    def test_sunday_not_trading(self):
        assert not is_trading_day(date(2024, 1, 14))

    def test_new_year_holiday_not_trading(self):
        assert not is_trading_day(date(2024, 1, 2))

    def test_jan_9_2024_first_session_after_holidays(self):
        assert is_trading_day(date(2024, 1, 9))

    def test_russia_day_holiday(self):
        assert not is_trading_day(date(2024, 6, 12))

    def test_may_holidays(self):
        assert not is_trading_day(date(2025, 5, 1))
        assert not is_trading_day(date(2025, 5, 8))

    def test_december_31_2024_not_trading(self):
        assert not is_trading_day(date(2024, 12, 31))


@pytest.mark.unit
class TestIsTradingTimeUtc:
    def test_naive_utc_open_is_trading(self):
        # 07:00 UTC == 10:00 MSK (session open, inclusive)
        assert is_trading_time_utc(datetime(2024, 1, 9, 7, 0))

    def test_naive_utc_close_excluded(self):
        # 15:50 UTC == 18:50 MSK (session end, exclusive)
        assert not is_trading_time_utc(datetime(2024, 1, 9, 15, 50))

    def test_last_minute_is_trading(self):
        assert is_trading_time_utc(datetime(2024, 1, 9, 15, 49))

    def test_before_open_not_trading(self):
        assert not is_trading_time_utc(datetime(2024, 1, 9, 6, 59))

    def test_after_close_not_trading(self):
        assert not is_trading_time_utc(datetime(2024, 1, 9, 16, 0))

    def test_morning_moscow_time_is_previous_night_utc(self):
        # 2024-01-09 11:00 MSK == 08:00 UTC
        assert is_trading_time_utc(datetime(2024, 1, 9, 8, 0))
        # The same MSK moment expressed via MSK-aware datetime also works
        assert is_trading_time_utc(datetime(2024, 1, 9, 11, 0, tzinfo=MSK))

    def test_holiday_not_trading(self):
        assert not is_trading_time_utc(datetime(2024, 6, 12, 8, 0))

    def test_weekend_not_trading(self):
        assert not is_trading_time_utc(datetime(2024, 1, 13, 8, 0))


@pytest.mark.unit
class TestSessionsBetween:
    def test_one_weekday_session(self):
        sessions = trading_sessions_between_utc(
            datetime(2024, 1, 9, 0, 0), datetime(2024, 1, 9, 23, 0))
        assert len(sessions) == 1
        assert sessions[0].start == datetime(2024, 1, 9, 7, 0)
        assert sessions[0].end == datetime(2024, 1, 9, 15, 50)

    def test_weekend_is_skipped(self):
        sessions = trading_sessions_between_utc(
            datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 15, 23, 0))
        # Fri, Mon; Sat/Sun skipped
        assert [s.start.date() for s in sessions] == [date(2024, 1, 12), date(2024, 1, 15)]

    def test_clipped_to_requested_range(self):
        sessions = trading_sessions_between_utc(
            datetime(2024, 1, 9, 10, 0), datetime(2024, 1, 9, 12, 0))
        assert sessions[0].start == datetime(2024, 1, 9, 10, 0)
        assert sessions[0].end == datetime(2024, 1, 9, 12, 0)

    def test_empty_range_returns_nothing(self):
        assert trading_sessions_between_utc(
            datetime(2024, 1, 9, 12, 0), datetime(2024, 1, 9, 10, 0)) == []

    def test_multi_day_range_includes_holiday_gap(self):
        # 2024-06-11 00:00 .. 2024-06-14 00:00: sessions on 11th and 13th; 12th is a holiday
        sessions = trading_sessions_between_utc(
            datetime(2024, 6, 11, 0, 0), datetime(2024, 6, 14, 0, 0))
        assert [s.start.date() for s in sessions] == [date(2024, 6, 11), date(2024, 6, 13)]


@pytest.mark.unit
class TestExpectedHourlyCandleStarts:
    def test_regular_day_has_nine_hourly_candles(self):
        starts = expected_hourly_candle_starts(date(2024, 1, 9))
        assert starts == [time(h) for h in range(7, 16)]

    def test_holiday_has_no_candles(self):
        assert expected_hourly_candle_starts(date(2024, 6, 12)) == []


@pytest.mark.unit
class TestToMsk:
    def test_naive_utc_converted(self):
        msk = to_msk(datetime(2024, 1, 9, 7, 0))
        assert msk.time() == time(10, 0)

    def test_aware_input_accepted(self):
        msk = to_msk(datetime(2024, 1, 9, 10, 0, tzinfo=MSK))
        assert msk.tzinfo is not None and msk.utcoffset().total_seconds() == 3 * 3600


@pytest.mark.unit
class TestMoexTradingWindowManager:
    def test_implements_interface_check(self):
        import asyncio

        manager = MoexTradingWindowManager()
        assert asyncio.run(manager.check_trade_available("x", datetime(2024, 1, 9, 8, 0)))
        assert not asyncio.run(manager.check_trade_available("x", datetime(2024, 1, 9, 16, 0)))

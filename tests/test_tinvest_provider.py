"""Unit tests for TInvestDataProvider response handling (stubbed gRPC)."""

from datetime import datetime

import pytest

from externalClients.TInvestApi.proto import marketdata_pb2
from ml.TInvestDataProvider import TInvestDataProvider


def make_provider_with(stub_response):
    provider = TInvestDataProvider.__new__(TInvestDataProvider)
    provider.api_key = 'test-key'
    provider.marketdata_stub = type('Stub', (), {
        'GetCandles': lambda self, request, metadata: _async(stub_response),
    })()
    return provider


@pytest.mark.unit
class TestGetHistoricalCandles:
    def test_empty_response_returns_typed_empty_dataframe(self):
        provider = make_provider_with(marketdata_pb2.GetCandlesResponse())
        df = _run(provider)
        assert df.empty
        assert list(df.columns) == [
            'time', 'open', 'high', 'low', 'close', 'volume', 'is_complete', 'source'
        ]

    def test_response_with_candles_is_sorted(self):
        response = marketdata_pb2.GetCandlesResponse()
        # add two candles out of order; helper builds them via constructor
        c1 = response.candles.add()
        c1.time.seconds = 1000
        c1.open.units, c1.close.units = 10, 11
        c1.high.units, c1.low.units = 12, 9
        c1.volume = 5
        c2 = response.candles.add()
        c2.time.seconds = 3600
        c2.open.units, c2.close.units = 11, 12
        c2.high.units, c2.low.units = 13, 10
        c2.volume = 7
        provider = make_provider_with(response)
        df = _run(provider)
        assert list(df['time']) == sorted(df['time'])
        assert len(df) == 2


def _run(provider):
    import asyncio

    async def call():
        return await provider.get_historical_candles(
            instrument_id='uid',
            from_time=datetime(2024, 1, 9, 7, 0),
            to_time=datetime(2024, 1, 9, 15, 50),
            interval=marketdata_pb2.CandleInterval.CANDLE_INTERVAL_HOUR,
        )

    return asyncio.run(call())


def _async(value):
    async def inner():
        return value
    return inner()

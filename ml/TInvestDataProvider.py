import pandas as pd
import asyncio
import logging
import os
import sys

from datetime import datetime, timedelta
from typing import Optional, List
from grpc import aio, ssl_channel_credentials
from google.protobuf.timestamp_pb2 import Timestamp

from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from externalClients.TInvestApi.proto import common_pb2, instruments_pb2, instruments_pb2_grpc, marketdata_pb2
from externalClients.TInvestApi.proto import marketdata_pb2_grpc
from externalClients.TInvestApi.proto.marketdata_pb2 import (
    GetCandlesRequest,
    GetCandlesResponse,
    HistoricCandle,
    CandleInterval,
    MarketDataRequest,
    MarketDataResponse,
    SubscribeCandlesRequest,
    SubscriptionAction,
    SubscriptionInterval
)

from externalClients.TInvestApi.proto.instruments_pb2 import (
    InstrumentRequest,
    InstrumentIdType
)


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

logger = logging.getLogger("[DataProvider]")


class TInvestDataProvider:
    def __init__(self, api_key: str, prod_endpoint: str = "invest-public-api.tinkoff.ru:443"):
        self.logger = logger
        self.api_key = api_key
        self.endpoint = prod_endpoint
        self.channel = None
        self.marketdata_stub = None
        self.instruments_stub = None
        self._initialize_connection()

    def _initialize_connection(self):
        """Initialize gRPC connection and stub.

        TINKOFF_API_ROOT_CERTS optionally points to a PEM file with TLS root
        certificates. Tinkoff signs its certificates with the Russian Trusted
        Root CA (NUC Minсifry), which is absent from the default roots bundled
        with grpcio, so on RU networks a bundle with those roots is required.
        """
        root_certs_path = os.getenv('TINKOFF_API_ROOT_CERTS')
        if root_certs_path:
            with open(root_certs_path, 'rb') as f:
                credentials = ssl_channel_credentials(root_certificates=f.read())
        else:
            credentials = ssl_channel_credentials()
        self.channel = aio.secure_channel(self.endpoint, credentials)
        self.marketdata_stub = marketdata_pb2_grpc.MarketDataServiceStub(self.channel)
        self.instruments_stub = instruments_pb2_grpc.InstrumentsServiceStub(self.channel)

    def _get_metadata(self):
        """Get authorization metadata for gRPC calls."""
        return [('authorization', f'Bearer {self.api_key}')]

    async def close(self):
        """Close the gRPC channel."""
        if self.channel:
            await self.channel.close()

    def _convert_quotation_to_float(self, quotation) -> float:
        """Convert Tinkoff Quotation type to float."""
        return float(quotation.units + quotation.nano / 1e9)

    def _convert_timestamp_to_datetime(self, timestamp) -> datetime:
        """Convert protobuf Timestamp to Python datetime."""
        return datetime.utcfromtimestamp(timestamp.seconds + timestamp.nanos / 1e9)

    async def get_historical_candles(
        self,
        instrument_id: str,
        from_time: datetime,
        to_time: datetime,
        interval: CandleInterval,
        candle_source_type: Optional[int] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Get historical candles for specified instrument and time range.

        Args:
            instrument_id: FIGI or instrument_uid
            from_time: Start time of the period
            to_time: End time of the period
            interval: Candle interval (see CandleInterval enum)
            candle_source_type: Optional candle source type
            limit: Optional maximum number of candles

        Returns:
            Pandas DataFrame with historical candles
        """
        # Convert datetime to protobuf Timestamp
        to_ts = Timestamp()
        to_ts.FromDatetime(to_time)

        # Create request
        request = GetCandlesRequest(
            instrument_id=instrument_id,
            to=to_ts,
            interval=interval,
            candle_source_type=candle_source_type,
            limit=limit
        )
        setattr(request, "from", from_time)

        # Make API call
        response: GetCandlesResponse = await self.marketdata_stub.GetCandles(
            request,
            metadata=self._get_metadata()
        )

        # Process candles into DataFrame
        candles = []
        for candle in response.candles:
            candles.append({
                'time': self._convert_timestamp_to_datetime(candle.time),
                'open': self._convert_quotation_to_float(candle.open),
                'high': self._convert_quotation_to_float(candle.high),
                'low': self._convert_quotation_to_float(candle.low),
                'close': self._convert_quotation_to_float(candle.close),
                'volume': candle.volume,
                'is_complete': candle.is_complete,
                'source': candle.candle_source
            })

        # keep columns even when no candles are returned (common for
        # illiquid instruments): callers index by column names
        df = pd.DataFrame(candles, columns=[
            'time', 'open', 'high', 'low', 'close', 'volume', 'is_complete', 'source'
        ])
        df.sort_values(by=['time'], inplace=True)

        return df

    async def subscribe_to_candles(
        self,
        instrument_ids: List[str],
        interval: SubscriptionInterval,
        callback: callable
    ) -> None:
        """
        Subscribe to real-time candle updates.

        Args:
            instrument_ids: List of instrument IDs to subscribe to
            interval: Subscription interval (see SubscriptionInterval enum)
            callback: Function to call when new data arrives
        """
        # Create subscription requests
        subscription_list = [
            SubscribeCandlesRequest(
                subscription_action=SubscriptionAction.SUBSCRIPTION_ACTION_SUBSCRIBE,
                instruments=[
                    SubscribeCandlesRequest.CandleInstrument(
                        instrument_id=inst_id,
                        interval=interval
                    )
                    for inst_id in instrument_ids
                ]
            )
        ]

        # Create market data request
        request = MarketDataRequest(
            subscribe_candles_request=subscription_list
        )

        # Start streaming
        async for response in self.marketdata_stub.MarketDataStream(
            iter([request]),
            metadata=self._get_metadata()
        ):
            if response.HasField('candle'):
                candle_data = {
                    'time': self._convert_timestamp_to_datetime(response.candle.time),
                    'open': self._convert_quotation_to_float(response.candle.open),
                    'high': self._convert_quotation_to_float(response.candle.high),
                    'low': self._convert_quotation_to_float(response.candle.low),
                    'close': self._convert_quotation_to_float(response.candle.close),
                    'volume': response.candle.volume,
                    'is_complete': response.candle.is_complete,
                    'instrument_id': response.candle.figi
                }
                await callback(candle_data)



    DEFAULT_RATE_LIMITER_DELAY = 0.25
    DEFAULT_CANDLE_COUNT = 100_000

    async def load_candle_data(
        self,
        train_period_end_utc: datetime,
        instrument_id: str,
        target_candle_count: int = DEFAULT_CANDLE_COUNT,
        rate_limiter_delay_seconds: float = DEFAULT_RATE_LIMITER_DELAY,
        verbose: bool = False
    ) -> pd.DataFrame:
        timestep = timedelta(hours=40)

        df = None
        current_end = train_period_end_utc
        current_start = current_end - timestep
        step_count = 1

        try:
            while True:
                if verbose:
                    self.logger.info(f"Step {step_count}. ")
                step_count += 1
                current_start = current_end - timestep

                new_df = await self.get_historical_candles(
                    instrument_id=instrument_id,
                    from_time=current_start,
                    to_time=current_end,
                    interval=CandleInterval.CANDLE_INTERVAL_1_MIN
                )

                if df is None:
                    df = new_df
                else:
                    df = pd.concat([new_df, df])

                if len(df) >= target_candle_count:
                    df = df.iloc[-target_candle_count:]
                    if verbose:
                        self.logger.info(f"Current df shape: {df.shape}")
                    break

                current_end = current_start
                if verbose:
                    self.logger.info(f"Current df shape: {df.shape}; new candles fetched = {new_df.shape[0]}")
                await asyncio.sleep(rate_limiter_delay_seconds)
        except Exception as e:
            self.logger.error(f"Unable to fetch data {e}")
            last_request_sent = {
                "instrument_id": instrument_id,
                "from_time": current_start,
                "to_time": current_end,
                "interval": CandleInterval.CANDLE_INTERVAL_1_MIN
            }
            self.logger.error(f"Last executed request: {last_request_sent}")

        return df

    async def get_instrument_info(self, instrument_id: str):
        request = InstrumentRequest(
            id_type=InstrumentIdType.Value("INSTRUMENT_ID_TYPE_UID"),
            id=instrument_id
        )
        response = await self.instruments_stub.ShareBy(request, metadata=self._get_metadata())
        return response.instrument

    async def get_moex_ticker_to_uid(self, tickers: List[str]) -> dict[str, str]:
        """Resolve MOEX tickers to instrument uids via a single Shares() call.

        Raises ValueError for tickers not found among MOEX base instruments.
        """
        request = instruments_pb2.InstrumentsRequest(
            instrument_status=common_pb2.InstrumentStatus.INSTRUMENT_STATUS_BASE,
        )
        response = await self.instruments_stub.Shares(request, metadata=self._get_metadata())

        wanted = set(tickers)
        resolved: dict[str, str] = {}
        for share in response.instruments:
            # the exchange field reflects the trading session mode and is
            # mostly 'unknown'; the main MOEX equity board is class_code TQBR
            if share.ticker in wanted and share.class_code == 'TQBR':
                resolved[share.ticker] = share.uid

        missing = sorted(wanted - set(resolved))
        if missing:
            # expected for GDRs and instruments off the main board
            # (e.g. TCSG, PIKK) - the caller decides whether to proceed
            logger.warning(f"Tickers not found on MOEX TQBR board: {missing}")
        if not resolved:
            raise ValueError("No requested tickers were found on MOEX TQBR board")
        return resolved

    async def load_candle_data_for_period(
        self,
        period_start_utc: datetime,
        period_end_utc: datetime,
        instrument_id: str,
        candle_interval: TimeFrameModel,
        rate_limiter_delay_seconds: float = DEFAULT_RATE_LIMITER_DELAY,
        verbose: bool = False
    ) -> pd.DataFrame:
        timestep = timedelta(hours=40)

        df = None
        current_end = period_end_utc
        current_start = current_end - timestep
        flag = True

        try:
            while flag:
                current_start = current_end - timestep
                if current_start < period_start_utc:
                    current_start = period_start_utc
                    flag = False

                if verbose:
                    self.logger.info(f"Fetching data for interval {current_start} - {current_end}. ")

                new_df = await self.get_historical_candles(
                    instrument_id=instrument_id,
                    from_time=current_start,
                    to_time=current_end,
                    interval=TInvestDataProvider._get_grpc_timeframe(candle_interval),
                )

                if df is None:
                    df = new_df
                else:
                    df = pd.concat([new_df, df])

                current_end = current_start
                if verbose:
                    self.logger.info(f"Current df shape: {df.shape}; new candles fetched = {new_df.shape[0]}\n")
                await asyncio.sleep(rate_limiter_delay_seconds)
        except Exception as e:
            self.logger.error(f"Unable to fetch data {e}")
            last_request_sent = {
                "instrument_id": instrument_id,
                "from_time": current_start,
                "to_time": current_end,
                "interval": CandleInterval.CANDLE_INTERVAL_1_MIN
            }
            self.logger.error(f"Last executed request: {last_request_sent}")

        return df

    @staticmethod
    def _get_grpc_timeframe(timeframe: TimeFrameModel) -> marketdata_pb2.CandleInterval:
        match timeframe:
            case TimeFrameModel.Unknown: raise ValueError("Invalid timeframe")
            case TimeFrameModel.OneMinute: return marketdata_pb2.CandleInterval.CANDLE_INTERVAL_1_MIN
            case TimeFrameModel.FiveMinutes: return marketdata_pb2.CandleInterval.CANDLE_INTERVAL_5_MIN
            case TimeFrameModel.ThirtyMinutes: return marketdata_pb2.CandleInterval.CANDLE_INTERVAL_30_MIN
            case TimeFrameModel.OneHour: return marketdata_pb2.CandleInterval.CANDLE_INTERVAL_HOUR
            case TimeFrameModel.OneDay: return marketdata_pb2.CandleInterval.CANDLE_INTERVAL_DAY

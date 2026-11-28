from datetime import datetime

from ml.data.interface.ITradingWindowManager import ITradingWindowManager
from ml.data.moex_calendar import is_trading_time_utc


class MoexTradingWindowManager(ITradingWindowManager):
    """Checks trading availability against the MOEX main session calendar.

    Timestamps follow the project convention of naive UTC.
    """

    async def check_trade_available(self, instrument_id: str, timestamp: datetime) -> bool:
        return is_trading_time_utc(timestamp)

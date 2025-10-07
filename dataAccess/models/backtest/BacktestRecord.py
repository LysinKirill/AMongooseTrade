from dataclasses import dataclass
from datetime import datetime
from dataAccess.models.backtest.BacktestStatus import BacktestStatus
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.user.UserInfo import UserInfo
from dataAccess.models.model.ShortModelInfo import ShortModelInfo


@dataclass(frozen=True)
class BacktestRecord:
    id: int
    user_info: UserInfo
    model_info: ShortModelInfo
    started_at: datetime | None
    finished_at: datetime | None
    test_period_start: datetime | None
    test_period_end: datetime | None
    status: BacktestStatus
    profit: float
    trades_count: int
    initial_balance: float
    final_balance: float | None
    created_at: datetime
    buy_threshold: float | None
    sell_threshold: float | None

    @classmethod
    def from_query_row(
            cls,
            id: int,
            user_id: int,
            email: str,
            invest_api_key: str,
            invest_account_id: str,
            model_id: int,
            instrument_id: str,
            model_name: str,
            model_type: ModelType,
            model_created_at: datetime,
            started_at: datetime | None,
            finished_at: datetime | None,
            test_period_start: datetime,
            test_period_end: datetime,
            status: str,
            profit: float,
            trades_count: int,
            initial_balance: float,
            final_balance: float | None,
            created_at: datetime,
            buy_threshold: float | None,
            sell_threshold: float | None,
            password_hash: str,
    ):
        return cls(
            id=id,
            user_info=UserInfo(
                id=user_id,
                email=email,
                invest_api_key=invest_api_key,
                invest_account_id=invest_account_id,
                hashed_password=password_hash,
            ),
            model_info=ShortModelInfo(
                id=model_id,
                instrument_id=instrument_id,
                name=model_name,
                model_type=model_type,
                created_at=model_created_at,
            ),
            started_at=started_at,
            finished_at=finished_at,
            test_period_start=test_period_start,
            test_period_end=test_period_end,
            status=BacktestStatus(status),
            profit=float(profit) if profit is not None else None,
            trades_count=trades_count,
            initial_balance=float(initial_balance) if initial_balance else None,
            final_balance=float(final_balance) if final_balance else None,
            created_at=created_at,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold
        )

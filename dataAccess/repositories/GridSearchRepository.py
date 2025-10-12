from datetime import datetime

from pydapper.commands import CommandsAsync

from dataAccess.interfaces.IGridSearchRepository import IGridSearchRepository
from dataAccess.interfaces.IPgConnectionProvider import IPgConnectionProvider
from dataAccess.models.backtest.GridSearchRecord import GridSearchRecord
from dataAccess.models.backtest.GridSerachStatus import GridSearchStatus


class GridSearchRepository(IGridSearchRepository):
    def __init__(self, connection_provider: IPgConnectionProvider):
        self.connection_provider = connection_provider

    #TODO: res_backtest.final_balance as best_final_portfolio_value i don't think this works as intended. Maybe it does not represent the whole portfolio value?
    GRID_SEARCH_FIELDS_FOR_SELECT = '''
        gs.id,
        gs.created_at,
        gs.search_period_start,
        gs.search_period_end,
        gs.status,
        gs.model_id,
        gs.started_by_user_id,
        gs.min_buy_threshold,
        gs.max_buy_threshold,
        gs.buy_sample_count,
        gs.min_sell_threshold,
        gs.max_sell_threshold,
        gs.sell_sample_count,
        gs.initial_balance,
        gs.started_at,
        gs.finished_at,
        res_backtest.buy_threshold as best_buy_threshold,
        res_backtest.sell_threshold as best_sell_threshold,
        res_backtest.final_balance as best_final_portfolio_value        
    '''

    async def create_grid_search(
            self,
            search_period_start: datetime,
            search_period_end: datetime,
            model_id: int,
            started_by_user_id: int,
            min_buy_threshold: float,
            max_buy_threshold: float,
            buy_sample_count: int,
            min_sell_threshold: float,
            max_sell_threshold: float,
            sell_sample_count: int,
            initial_balance: float
    ) -> int:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            grid_search_id = await commands.execute_scalar_async(
                '''
                INSERT INTO grid_searches (
                    search_period_start,
                    search_period_end,
                    model_id,
                    started_by_user_id,
                    status,
                    initial_balance,
                    min_buy_threshold,
                    max_buy_threshold,
                    buy_sample_count,
                    min_sell_threshold,
                    max_sell_threshold,
                    sell_sample_count
                )
                VALUES
                (
                    ?search_period_start?,
                    ?search_period_end?,
                    ?model_id?,
                    ?started_by_user_id?,
                    ?status?,
                    ?initial_balance?,
                    ?min_buy_threshold?,
                    ?max_buy_threshold?,
                    ?buy_sample_count?,
                    ?min_sell_threshold?,
                    ?max_sell_threshold?,
                    ?sell_sample_count?
                )
                RETURNING id;
                ''',
                param={
                    "search_period_start": search_period_start,
                    "search_period_end": search_period_end,
                    "model_id": model_id,
                    "started_by_user_id": started_by_user_id,
                    "status": GridSearchStatus.PENDING.value,
                    "initial_balance": initial_balance,
                    "min_buy_threshold": min_buy_threshold,
                    "max_buy_threshold": max_buy_threshold,
                    "buy_sample_count": buy_sample_count,
                    "min_sell_threshold": min_sell_threshold,
                    "max_sell_threshold": max_sell_threshold,
                    "sell_sample_count": sell_sample_count,
                }
            )

            return grid_search_id

    async def get_grid_search(
            self,
            grid_search_id: int
    ) -> GridSearchRecord | None:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            grid_search = await commands.query_first_or_default_async(
                f'''
                SELECT
                {GridSearchRepository.GRID_SEARCH_FIELDS_FOR_SELECT}
                FROM grid_searches gs
                LEFT JOIN backtests res_backtest
                ON gs.best_backtest_id = res_backtest.id
                WHERE gs.id = ?grid_search_id?
                LIMIT 1;
                ''',
                param={"grid_search_id": grid_search_id},
                model=GridSearchRecord.from_query_row,
                default=None
            )

            return grid_search

    async def get_first_grid_search_by_status(self, status: GridSearchStatus) -> GridSearchRecord | None:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            grid_search = await commands.query_first_or_default_async(
                f'''
                SELECT
                {GridSearchRepository.GRID_SEARCH_FIELDS_FOR_SELECT}
                FROM grid_searches gs
                LEFT JOIN backtests res_backtest
                ON gs.best_backtest_id = res_backtest.id
                WHERE gs.status = ?status?
                ORDER BY gs.created_at ASC
                LIMIT 1;
                ''',
                param={"status": status},
                model=GridSearchRecord.from_query_row,
                default=None
            )

            return grid_search

    async def update_grid_search(
            self,
            backtest_id: int,
            status: GridSearchStatus,
            best_backtest_id: int | None = None,
            started_at: datetime | None = None,
            finished_at: datetime | None = None
    ) -> bool:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            affected_rows = await commands.execute_async(
                f'''
                UPDATE grid_searches gs
                SET 
                    status = ?status?,
                    started_at = COALESCE(?started_at?, gs.started_at),
                    finished_at = COALESCE(?finished_at?, gs.finished_at),
                    best_backtest_id = COALESCE(?best_backtest_id?, gs.best_backtest_id)
                WHERE gs.id = ?backtest_id?
                ''',
                param={
                    "backtest_id": backtest_id,
                    "status": status.value,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "best_backtest_id": best_backtest_id,
                }
            )

            return affected_rows != 0

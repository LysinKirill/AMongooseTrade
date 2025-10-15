from enum import Enum


class BusinessErrorCode(Enum):
    Unknown = 0
    ModelNotFound = 1
    ExecutionNotFound = 2
    InvalidExecutionStateTransition = 3
    UserNotFound = 4
    BacktestNotFound = 5
    BacktestAlreadyQueued = 6
    InvalidBacktestStateTransition = 7
    InvestApiKeyNotSet = 7
    AccountAlreadyExists = 8
    AmbiguousInstrument = 9
    InvestAccountNotFound = 10
    IncompletePortfolio = 11
    ModelKindResolveFailed = 12
    TrainingSessionNotFound = 13
    InvalidGridSearchStateTransition = 14

    def __str__(self) -> str    :
        return self.name

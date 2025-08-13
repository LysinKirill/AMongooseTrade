from enum import Enum


class ValidationErrorCode(Enum):
    Unknown = 0,
    ExpectedPositiveValue = 1
    AllowedTimeIntervalExceeded = 2
    MinimumLengthNotReached = 3
    InvalidSymbolEncountered = 4
    EmailCannotBeEmpty = 5
    EmailMaxLengthExceeded = 6
    InvalidEmailFormat = 7
    StartTimestampShouldPrecedeEnd = 8

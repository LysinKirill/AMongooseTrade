from enum import Enum


class GridSearchStatusModel(str, Enum):
    UNKNOWN = 'unknown'
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    CANCELLED = 'cancelled'

from dataclasses import dataclass
from datetime import datetime


@dataclass
class MissingInterval:
    start: datetime
    end: datetime
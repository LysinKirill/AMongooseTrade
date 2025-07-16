from dataclasses import dataclass


@dataclass(frozen=True)
class LoginRequestModel:
    email: str
    password: str

from dataclasses import dataclass


@dataclass(frozen=True)
class RegisterAccountResponseModel:
    access_token: str

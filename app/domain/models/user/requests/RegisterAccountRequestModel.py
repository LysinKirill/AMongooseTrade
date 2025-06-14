from dataclasses import dataclass


@dataclass(frozen=True)
class RegisterAccountRequestModel:
    email: str
    password: str
    invest_api_key_prod: str | None
    invest_account_id: str | None

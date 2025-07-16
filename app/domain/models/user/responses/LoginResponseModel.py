from dataclasses import dataclass


@dataclass(frozen=True)
class LoginResponseModel:
    access_token: str

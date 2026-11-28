import os

from dotenv import dotenv_values, load_dotenv


def load_env(path: str = '.env', override: bool = False) -> None:
    """Load a .env file and normalize its values.

    Precedence follows the standard convention: variables already present in
    the environment win over the file (override=False). After loading, values
    of the file's keys are stripped of stray whitespace and control characters
    such as '\r' - which silently corrupts passwords, JWT secrets and API
    tokens when the .env is saved with Windows (CRLF) line endings.
    """
    load_dotenv(path, override=override)
    for key in dotenv_values(path):
        if key in os.environ:
            os.environ[key] = os.environ[key].strip()

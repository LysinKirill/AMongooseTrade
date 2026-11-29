"""Unit tests for the .env loader with value normalization."""

import os

import pytest

from app.configuration.EnvLoader import load_env


@pytest.fixture
def clean_env(monkeypatch):
    """Keep os.environ changes out of other tests."""
    saved = dict(os.environ)
    yield
    for key in list(os.environ):
        if key not in saved:
            del os.environ[key]
    os.environ.update(saved)


@pytest.mark.unit
class TestLoadEnv:
    def test_strips_crlf_from_values(self, tmp_path, clean_env):
        env_file = tmp_path / '.env'
        env_file.write_bytes(
            b'MY_TOKEN=t.abc123\r\n'
            b'MY_PASSWORD=s3cret\r\n'
        )
        load_env(str(env_file))
        assert os.environ['MY_TOKEN'] == 't.abc123'
        assert os.environ['MY_PASSWORD'] == 's3cret'

    def test_strips_surrounding_whitespace(self, tmp_path, clean_env):
        env_file = tmp_path / '.env'
        env_file.write_text('MY_KEY =  spaced value  \n')
        load_env(str(env_file))
        assert os.environ['MY_KEY'] == 'spaced value'

    def test_clean_values_untouched(self, tmp_path, clean_env):
        env_file = tmp_path / '.env'
        env_file.write_text('MY_FLAG=1\n')
        load_env(str(env_file))
        assert os.environ['MY_FLAG'] == '1'

    def test_env_variable_wins_over_file(self, tmp_path, clean_env, monkeypatch):
        env_file = tmp_path / '.env'
        env_file.write_text('MY_VAR=from_file\r\n')
        monkeypatch.setenv('MY_VAR', 'from_shell')
        load_env(str(env_file))
        assert os.environ['MY_VAR'] == 'from_shell'

    def test_stale_shell_value_with_cr_gets_normalized(self, tmp_path, clean_env, monkeypatch):
        # shell env inherited from an earlier `source .env` of a CRLF file
        env_file = tmp_path / '.env'
        env_file.write_text('MY_VAR=clean\r\n')
        monkeypatch.setenv('MY_VAR', 'from_shell\r')
        load_env(str(env_file))
        assert os.environ['MY_VAR'] == 'from_shell'

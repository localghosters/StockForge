"""Credential storage and popup tests with fake keys and a fake Alpaca."""

import os
import stat

import pytest
from streamlit.testing.v1 import AppTest

import data.alpaca
from visualisation import alpaca_section
from data import credentials
from data.providers import DataProviderError

KEY, SECRET = "PKFAKEFAKEFAKE000001", "fakeSecretValue0000000000000000000000001"  # secretshield:ignore  (false positive: no real credential)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("STOCKFORGE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    monkeypatch.setattr(credentials, "_keyring", lambda: None)
    return tmp_path / "cfg" / "alpaca.json"


def test_save_load_replace_delete(isolated):
    assert credentials.load() is None
    credentials.save(KEY, SECRET)
    credentials.save(KEY, "replacement")
    assert credentials.load() == (KEY, "replacement", "local file")
    if os.name == "posix":
        assert stat.S_IMODE(isolated.stat().st_mode) == 0o600
    credentials.delete()
    assert credentials.load() is None and not isolated.exists()


@pytest.mark.parametrize("status", [401, 403, 500])
def test_rejected_keys_raise_without_leaking(status):
    with pytest.raises(DataProviderError) as caught:
        data.alpaca.check_credentials(KEY, SECRET, transport=lambda u, h: (status, {}, b""))
    assert KEY not in str(caught.value) and SECRET not in str(caught.value)


def test_library_errors_do_not_leak():
    def boom(url, headers):
        raise ValueError(f"bad header {headers}")

    with pytest.raises(DataProviderError) as caught:
        data.alpaca.check_credentials(KEY, SECRET, transport=boom)
    assert SECRET not in str(caught.value) and caught.value.__suppress_context__


def app():  # noqa
    at = AppTest.from_string(
        "from visualisation.alpaca_section import render_alpaca\nrender_alpaca()").run()
    assert not at.text_input  # works unconfigured, no popup on the default provider
    return at.selectbox(key="data_provider").select("Alpaca").run()


@pytest.mark.parametrize("accepted", [True, False])
def test_popup_saves_only_accepted_keys(monkeypatch, capsys, accepted):
    def fake(key, secret):
        if not accepted:
            raise DataProviderError("Alpaca rejected these keys. Nothing was saved.")

    monkeypatch.setattr(alpaca_section, "check_credentials", fake)
    at = app()
    at.text_input(key="alpaca_key_input").input(KEY)
    at.text_input(key="alpaca_secret_input").input(SECRET)
    next(b for b in at.button if b.label == "Connect").click()
    at.run()
    assert not at.exception
    assert (credentials.load() is not None) is accepted
    shown = [str(e.value) for group in (at.error, at.success, at.caption, at.markdown)
             for e in group]
    assert not any(SECRET in text for text in shown)
    assert SECRET not in "".join(capsys.readouterr())

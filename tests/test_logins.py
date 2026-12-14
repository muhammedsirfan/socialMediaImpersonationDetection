"""Logins: one attempt, session reused, and no retry after a failure (protects accounts)."""
from unittest.mock import MagicMock

import pytest

from detector import config
from detector.scrapers import instagram, linkedin

SITES = [(linkedin, "LINKEDIN_USERNAME", "LINKEDIN_PASSWORD"), (instagram, "IG_USER", "IG_PASS")]


@pytest.fixture(params=SITES, ids=["linkedin", "instagram"])
def site(request, monkeypatch, tmp_path):
    module, user, password = request.param
    monkeypatch.setattr(config, user, "user")
    monkeypatch.setattr(config, password, "pass")
    monkeypatch.setattr(module, "_login_failed", False)
    monkeypatch.setattr(module, "COOKIE_FILE", tmp_path / "cookies.json")
    return module, user


def _logged_out():
    driver = MagicMock()
    driver.get_cookie.return_value = None
    return driver


def test_failed_login_not_retried(site, monkeypatch):
    module, _ = site
    submit = MagicMock(return_value=False)
    monkeypatch.setattr(module, "submit_login", submit)
    assert module._login(_logged_out()) is False
    assert module._login(_logged_out()) is False      # second profile, new browser
    assert submit.call_count == 1


def test_no_credentials_never_logs_in(site, monkeypatch):
    module, user = site
    monkeypatch.setattr(config, user, "")
    driver = _logged_out()
    assert module._login(driver) is False
    driver.get.assert_not_called()


def test_saved_session_is_reused(site, monkeypatch):
    module, _ = site
    submit = MagicMock(return_value=True)
    monkeypatch.setattr(module, "submit_login", submit)
    first = _logged_out()
    first.get_cookies.return_value = [{"name": module.SESSION, "value": "abc"}]
    assert module._login(first) is True

    second = MagicMock()
    second.get_cookie.side_effect = [None, {"value": "abc"}] if module is instagram else [{"value": "abc"}]
    assert module._login(second) is True
    assert submit.call_count == 1                     # no second password login

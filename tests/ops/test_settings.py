import pytest

from ops.settings import AdminSettings, Settings


def test_default_settings_validate() -> None:
    settings = Settings()
    assert settings.http.port == 1338
    assert settings.admin.require_token is True


def test_settings_reject_short_admin_token() -> None:
    with pytest.raises(ValueError):
        Settings(admin=AdminSettings(token="short"))

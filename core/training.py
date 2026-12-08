"""Local code verification for developer training and identity changes."""

import hmac

from innova.config import Settings


def has_configured_trainer_codes(settings: Settings) -> bool:
    return any(
        (
            settings.trainer_anushka_code,
            settings.trainer_dibyaraj_code,
            settings.trainer_mohan_code,
        )
    )


def authenticate_trainer(code: str, settings: Settings) -> str | None:
    candidate = code.strip().encode("utf-8")
    if not candidate:
        return None
    trainers = (
        ("Anushka", settings.trainer_anushka_code),
        ("Dibyaraj", settings.trainer_dibyaraj_code),
        ("Mohan", settings.trainer_mohan_code),
    )
    authenticated: str | None = None
    for name, configured_code in trainers:
        if configured_code and hmac.compare_digest(
            candidate, configured_code.encode("utf-8")
        ):
            authenticated = name
    return authenticated


def verify_developer_change_code(code: str, settings: Settings) -> bool:
    candidate = code.strip().encode("utf-8")
    expected = settings.developer_change_code.encode("utf-8")
    return bool(candidate and expected) and hmac.compare_digest(candidate, expected)

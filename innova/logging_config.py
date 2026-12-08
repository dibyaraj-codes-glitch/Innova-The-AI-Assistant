"""Application logging configuration."""

import logging

from innova.config import Settings


def configure_logging(settings: Settings | None = None) -> None:
    """Configure console and file logging using the provided settings."""
    settings = settings or Settings.from_env()
    settings.log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(settings.log_file, encoding="utf-8"),
        ],
        force=True,
    )

import logging

import pytest

from heng_seng_agent.logging_config import configure_logging


def test_configure_logging_sets_root_level() -> None:
    logger = configure_logging("DEBUG")
    assert logger.name == "heng_seng_agent"
    assert logging.getLogger().level == logging.DEBUG


def test_configure_logging_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="Unsupported log level"):
        configure_logging("TRACE")

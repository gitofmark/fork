import logging

import pytest

from subedar_vision import debug_logger
from subedar_vision.platform_info import get_platform_info


@pytest.fixture(autouse=True)
def _reset_caches():
    """Clear lru_caches and detach file handlers between tests."""
    get_platform_info.cache_clear()
    yield
    get_platform_info.cache_clear()
    # Remove any file handlers added by a test so log files are not left open
    for handler in list(debug_logger.logger.handlers):
        if getattr(handler, "_subedar_kind", None) == "file":
            debug_logger.logger.removeHandler(handler)
            handler.close()
    debug_logger.logger.setLevel(logging.DEBUG)

import logging

from subedar_vision.debug_logger import get_logger, logger, setup_logger


def _kinds():
    return [getattr(h, "_subedar_kind", None) for h in logger.handlers]


def test_logger_has_console_handler_on_import():
    assert "console" in _kinds()


def test_setup_logger_debug_true_creates_file(tmp_path):
    setup_logger(log_dir=str(tmp_path), debug=True, force=True)
    assert "console" in _kinds() and "file" in _kinds()
    logger.info("hello-from-test")
    for handler in logger.handlers:
        handler.flush()
    files = list(tmp_path.glob("debug_*.log"))
    assert len(files) == 1
    assert "hello-from-test" in files[0].read_text(encoding="utf-8")


def test_setup_logger_debug_false_has_no_file(tmp_path):
    setup_logger(log_dir=str(tmp_path), debug=False, force=True)
    assert "console" in _kinds()
    assert "file" not in _kinds()
    logger.info("console only")
    assert list(tmp_path.glob("*.log")) == []


def test_setup_logger_is_idempotent(tmp_path):
    setup_logger(log_dir=str(tmp_path), debug=True, force=True)
    count = len(logger.handlers)
    setup_logger(log_dir=str(tmp_path), debug=True)
    assert len(logger.handlers) == count


def test_get_logger_returns_same_logger():
    assert get_logger() is logger
    assert logger.name == "robot_vision"
    assert logger.level == logging.DEBUG

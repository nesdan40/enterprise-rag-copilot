"""Shared logging configuration for the application."""

import logging


APPLICATION_LOGGER_NAME = "rag_copilot"
DEFAULT_LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a configured application logger scoped to a module name.

    Args:
        name: Name used to create the child logger.

    Returns:
        A configured logger associated with the supplied name.
    """
    application_logger = logging.getLogger(APPLICATION_LOGGER_NAME)

    if not application_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        application_logger.addHandler(handler)
        application_logger.setLevel(DEFAULT_LOG_LEVEL)
        application_logger.propagate = False

    return application_logger.getChild(name)

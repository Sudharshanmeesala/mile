import logging
import os
from typing import Any

def setup_logging(log_file: str = "outputs/reports/project.log") -> None:
    """Sets up the logging configuration."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def ensure_directories(directories: list[str]) -> None:
    """Ensures that the specified directories exist."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def get_logger(name: str) -> logging.Logger:
    """Returns a logger instance with the given name."""
    return logging.getLogger(name)

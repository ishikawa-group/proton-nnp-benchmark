import logging
import sys
from pathlib import Path


def setup_logging(output_dir, name='mattersim'):
    """
    Setup logging configuration

    Args:
        output_dir (str or Path): Directory where log files will be saved.
        name (str): Name of the logger. Default is 'mattersim'.
    Returns:
        logger (logging.Logger): Configured logger instance.
    """

    log_file = Path(output_dir) / f"{name}.log"

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

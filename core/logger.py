import logging
import os
from logging.handlers import TimedRotatingFileHandler

LOGS_DIR = "logs"


def setup_logging():
    """
    Sets up logging with:
    - Console handler: INFO level, colored-friendly format
    - Daily rotating file handler: one file per day, kept for 30 days
      Format: logs/chatbot_YYYY-MM-DD.log
    """
    os.makedirs(LOGS_DIR, exist_ok=True)

    log_format = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Console handler ────────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_format)

    # ── Daily rotating file handler ────────────────────────────────────────────
    # Rotates at midnight, keeps 30 days of logs
    # Files named: logs/chatbot.log → rotated to logs/chatbot.log.2026-05-06
    file_handler = TimedRotatingFileHandler(
        filename=os.path.join(LOGS_DIR, "chatbot.log"),
        when="midnight",        # rotate at midnight
        interval=1,             # every 1 day
        backupCount=30,         # keep last 30 days
        encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(log_format)
    file_handler.suffix = "%Y-%m-%d"  # e.g. chatbot.log.2026-05-07

    # ── Root logger ────────────────────────────────────────────────────────────
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid duplicate handlers on Streamlit reruns
    if not root_logger.handlers:
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    logging.getLogger("httpx").setLevel(logging.WARNING)        # suppress HTTP noise
    logging.getLogger("chromadb").setLevel(logging.WARNING)     # suppress chroma noise
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    logging.getLogger(__name__).info("Logging initialized.")
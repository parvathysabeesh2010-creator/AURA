"""
==========================================================
AURA Logger
==========================================================

Author: Parvathy Sabeesh
==========================================================
"""

import logging

from pathlib import Path

from src import config


def setup_logger():

    Path(config.LOG_DIR).mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.basicConfig(

        level=logging.INFO,

        format="%(asctime)s | %(levelname)s | %(message)s",

        handlers=[

            logging.FileHandler(config.LOG_FILE),

            logging.StreamHandler(),

        ],
    )

    return logging.getLogger(config.PROJECT_NAME)
"""Daily scheduler — triggers the full CNE5 pipeline after market close.

The scheduler runs Monday—Friday at 15:30 local time by default (configurable).
Use ``--now`` to run the pipeline immediately (e.g. for backfill or testing).

Usage
-----
    python -m covariance_engine.scheduler            # start daemon
    python -m covariance_engine.scheduler --now      # run once right now
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, date
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler

from covariance_engine.cov_engine import CovEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Daily pipeline runner
# ---------------------------------------------------------------------------


def run_daily_pipeline(target_date: Optional[str] = None) -> None:
    """Run the full covariance-matrix pipeline for *target_date*.

    Parameters
    ----------
    target_date : str or None
        ``"YYYY-MM-DD"`` format.  Defaults to today.
    """
    if target_date is None:
        target_date = date.today().strftime("%Y-%m-%d")

    engine = CovEngine()
    logger.info("Starting pipeline for %s", target_date)

    try:
        engine._run_pipeline(target_date)
        logger.info("Pipeline completed successfully for %s", target_date)
    except Exception as exc:
        logger.error("Pipeline FAILED for %s: %s", target_date, exc)
        raise


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def start_scheduler(run_time: str = "15:30") -> BackgroundScheduler:
    """Start the background APScheduler.

    Parameters
    ----------
    run_time : str
        ``"HH:MM"`` in 24-hour local time.  Defaults to ``"15:30"``.

    Returns
    -------
    BackgroundScheduler
        The running scheduler instance.
    """
    hour_str, minute_str = run_time.split(":")
    hour, minute = int(hour_str), int(minute_str)

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        run_daily_pipeline,
        trigger="cron",
        day_of_week="mon-fri",
        hour=hour,
        minute=minute,
    )
    scheduler.start()

    logger.info(
        "Scheduler started — will run daily Mon–Fri at %02d:%02d",
        hour,
        minute,
    )
    return scheduler


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if len(sys.argv) > 1 and sys.argv[1] == "--now":
        run_daily_pipeline()
    else:
        sched = start_scheduler()
        try:
            import time as _time

            while True:
                _time.sleep(60)
        except KeyboardInterrupt:
            sched.shutdown(wait=False)
            logger.info("Scheduler shut down.")

#!/usr/bin/env python3
"""
Scheduler for batch prediction pipeline.
Runs predictions periodically using APScheduler.
"""

import sys
import os
import logging
from datetime import datetime
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.pipeline import run_batch_prediction, setup_logging
from config.settings import settings

logger = logging.getLogger(__name__)


def scheduled_job():
    """Wrapper for the batch prediction job."""
    logger.info("=" * 60)
    logger.info(f"SCHEDULED JOB STARTED at {datetime.now()}")
    logger.info("=" * 60)

    try:
        run_batch_prediction()
        logger.info(f"SCHEDULED JOB COMPLETED at {datetime.now()}")
    except Exception as e:
        logger.error(f"SCHEDULED JOB FAILED: {e}", exc_info=True)


def main():
    """Main scheduler function."""
    setup_logging()

    logger.info("Starting Batch Prediction Scheduler")
    logger.info(f"Job will run every {settings.SCHEDULE_INTERVAL_MINUTES} minutes")
    logger.info(f"Batch size: {settings.BATCH_SIZE}")

    # Create scheduler
    scheduler = BlockingScheduler()

    # Add job
    scheduler.add_job(
        scheduled_job,
        IntervalTrigger(minutes=settings.SCHEDULE_INTERVAL_MINUTES),
        id='batch_prediction',
        name='Batch Vacancy Response Prediction',
        replace_existing=True
    )

    # Run once immediately on startup
    logger.info("Running initial prediction job...")
    scheduled_job()

    try:
        logger.info("Scheduler started. Press Ctrl+C to stop.")
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")
        scheduler.shutdown()


if __name__ == '__main__':
    main()
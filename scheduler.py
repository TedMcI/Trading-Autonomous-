import time
import logging
from datetime import datetime

from ciq_factor_system.pipeline import run_daily_pipeline

logger = logging.getLogger(__name__)


def run_daily_scheduler(input_dir, output_dir, run_time="09:30"):
    """
    Simple scheduler loop (no external dependencies).
    Runs pipeline once per day at specified time.
    """

    logger.info(f"⏰ Scheduler started. Waiting for {run_time} daily run")

    while True:
        now = datetime.now().strftime("%H:%M")

        if now == run_time:
            logger.info("🚀 Triggering daily pipeline run")

            try:
                run_daily_pipeline(output_dir=output_dir)
                logger.info("✅ Daily pipeline completed")
            except Exception as e:
                logger.error(f"❌ Pipeline failed: {e}")

            # sleep 60 seconds to avoid double run
            time.sleep(60)

        time.sleep(10)
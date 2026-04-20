import argparse
import logging
import sys

from ciq_factor_system.pipeline.daily_pipeline import run_daily_pipeline
from ciq_factor_system.scheduler import run_daily_scheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Institutional Quant Pipeline")

    parser.add_argument("--run-daily",  action="store_true", help="Run daily pipeline (paper trading)")
    parser.add_argument("--schedule",   action="store_true", help="Run on a daily schedule automatically")
    parser.add_argument("--alpaca",     action="store_true", help="Execute trades via Alpaca (paper by default)")
    parser.add_argument("--live",       action="store_true", help="LIVE trading via Alpaca (use with extreme caution)")
    parser.add_argument("--output-dir", default="./outputs", help="Output directory")
    parser.add_argument("--input-dir",  default="./data",    help="Input data directory")
    parser.add_argument("--time",       default="09:35",     help="Scheduled run time (HH:MM)")

    args = parser.parse_args()

    # ── Paper or Alpaca trading ───────────────────────────
    if args.run_daily:
        logger.info("🚀 STARTING DAILY PIPELINE")

        if args.alpaca or args.live:
            if args.live:
                logger.warning("⚠️  LIVE TRADING MODE — real money will be used")
                import os
                os.environ["ALPACA_PAPER"] = "false"
            else:
                logger.info("📄 Alpaca PAPER trading mode")
                import os
                os.environ["ALPACA_PAPER"] = "true"

            run_daily_pipeline(output_dir=args.output_dir, broker_mode="alpaca")
        else:
            run_daily_pipeline(output_dir=args.output_dir, broker_mode="paper")

        return

    # ── Scheduled mode ────────────────────────────────────
    if args.schedule:
        logger.info(f"⏰ SCHEDULER MODE — will run at {args.time} daily")
        run_daily_scheduler(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            run_time=args.time
        )
        return

    logger.info("Usage:")
    logger.info("  --run-daily          Run pipeline with paper trading")
    logger.info("  --run-daily --alpaca Run pipeline with Alpaca paper trading")
    logger.info("  --run-daily --live   Run pipeline with Alpaca LIVE trading")
    logger.info("  --schedule           Run automatically every day at 9:35am")


if __name__ == "__main__":
    main()

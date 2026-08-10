"""CLI entry point — ``python -m covariance_engine [--date DATE]``."""
import argparse
from datetime import date

from covariance_engine import compute_covariance


def main():
    p = argparse.ArgumentParser(
        description="CNE5 Daily Covariance Matrix Engine"
    )
    p.add_argument(
        "--date", default=None,
        help="Target date (YYYY-MM-DD). Default: today.",
    )
    args = p.parse_args()

    end_date = args.date or date.today().strftime("%Y-%m-%d")
    compute_covariance(end_date)
    print(f"\nDone — {end_date}")


if __name__ == "__main__":
    main()

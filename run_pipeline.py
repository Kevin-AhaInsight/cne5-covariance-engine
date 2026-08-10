"""Run the full CNE5 covariance matrix pipeline.

Usage:  python run_pipeline.py [end_date]

If *end_date* is omitted, the latest cached data is used.
Results are saved to data/output/ automatically.
"""
import sys
from datetime import date

from covariance_engine.pipeline import compute_covariance

end_date = sys.argv[1] if len(sys.argv) > 1 else date.today().strftime("%Y-%m-%d")
compute_covariance(end_date)

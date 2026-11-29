"""Write an Evidently drift report (HTML + JSON summary) from the request log.

uv run python -m src.generate_report --name baseline_report --first 2000
"""

import argparse
import json

from src.config import REPORT_DIR
from src.monitoring import load_current, run_drift, write_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="data_drift_report")
    parser.add_argument(
        "--last", type=int, default=None, help="use only the last N logged requests"
    )
    parser.add_argument(
        "--first", type=int, default=None, help="use only the first N logged requests"
    )
    args = parser.parse_args()

    current = load_current(last=args.last)
    if args.first:
        current = load_current().head(args.first)
    snapshot, summary = run_drift(current)
    html = write_report(snapshot, args.name)
    (REPORT_DIR / f"{args.name}.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {html}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

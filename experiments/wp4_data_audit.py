"""Verify official PneumoniaMNIST non-test data without decoding the locked test set."""

import argparse
import json
from pathlib import Path

from medpareto.medical_data import audit_pneumoniamnist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_pneumoniamnist(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Verified non-test integrity report: {args.output}")


if __name__ == "__main__":
    main()

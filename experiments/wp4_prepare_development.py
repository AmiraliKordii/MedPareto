"""Prepare investigator-approved non-test partitions and export development data only."""

import argparse
from pathlib import Path

from medpareto.medical_partition import prepare_development


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("official", "prospective"), required=True)
    parser.add_argument("--selection-normal", type=int)
    parser.add_argument("--selection-pneumonia", type=int)
    parser.add_argument("--choice-date", required=True, help="Date of investigator approval (YYYY-MM-DD)")
    args = parser.parse_args()
    counts = None
    if args.selection_normal is not None or args.selection_pneumonia is not None:
        counts = (args.selection_normal, args.selection_pneumonia)
    manifest = prepare_development(
        args.dataset, args.audit, args.output_dir, mode=args.mode,
        selection_counts=counts, choice_date=args.choice_date,
    )
    for subset, info in manifest["subsets"].items():
        print(f"{subset}: {info['class_counts']}")
    print(f"Prepared development-only package: {args.output_dir / 'development_only.npz'}")


if __name__ == "__main__":
    main()

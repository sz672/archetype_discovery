from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULES_ROOT = REPO_ROOT / "modules"
if str(MODULES_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULES_ROOT))

from cate_abstention.sanity import run_sanity_check


def main():
    parser = argparse.ArgumentParser(description="Run a lightweight figure-generation sanity check.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "Figures" / "sanity")
    parser.add_argument("--example1-grid-size", type=int, default=100)
    parser.add_argument("--theorem5-grid-size", type=int, default=35)
    parser.add_argument("--report-grid-size", type=int, default=35)
    args = parser.parse_args()

    summary = run_sanity_check(
        args.output_root,
        example1_grid_size=args.example1_grid_size,
        theorem5_grid_size=args.theorem5_grid_size,
        report_grid_size=args.report_grid_size,
        sigma_values=[2e-4, 8e-4, 1e-3],
    )
    print(f"Sanity outputs -> {summary['output_root']}")
    for key, outputs in summary["outputs"].items():
        print(f"{key}: {len(outputs)} files")


if __name__ == "__main__":
    main()

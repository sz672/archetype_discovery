from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULES_ROOT = REPO_ROOT / "modules"
if str(MODULES_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULES_ROOT))

from cate_abstention.example1 import run_acic_example, run_example1_simulation


def main():
    parser = argparse.ArgumentParser(description="Generate Example 1 figures.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "Figures" / "example1")
    parser.add_argument("--grid-size", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--round-digits", type=int, default=12)
    parser.add_argument("--skip-acic", action="store_true")
    args = parser.parse_args()

    sim = run_example1_simulation(
        args.output_root,
        grid_size=args.grid_size,
        k=args.k,
        round_digits=args.round_digits,
    )
    print(f"Simulation figures -> {args.output_root}")
    print(f"Simulation weighted SSE = {sim['metadata']['weighted_sse']:.6f}")

    if not args.skip_acic:
        acic = run_acic_example(
            args.output_root / "acic",
            k=args.k,
            round_digits=args.round_digits,
        )
        print(f"ACIC figures -> {args.output_root / 'acic'}")
        print(f"ACIC weighted SSE = {acic['metadata']['weighted_sse']:.6f}")


if __name__ == "__main__":
    main()

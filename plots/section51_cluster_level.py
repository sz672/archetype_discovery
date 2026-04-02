from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULES_ROOT = REPO_ROOT / "modules"
if str(MODULES_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULES_ROOT))

from cate_abstention.section51_cluster_level import (
    DEFAULT_REPRESENTATIVE_SIGMA2,
    DEFAULT_SIGMA_GRID,
    run_section51_cluster_level,
)


def _parse_sigma_values(raw: str | None):
    if raw is None:
        return DEFAULT_SIGMA_GRID.copy()
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(description="Generate the four Section 5.1 cluster-level abstention figures.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "Figures" / "section51_cluster_level")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--grid-size", type=int, default=300)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--round-digits", type=int, default=12)
    parser.add_argument("--sigma-values", type=str, default=None, help="Comma-separated sigma^2 grid.")
    parser.add_argument("--representative-sigma2", type=float, default=DEFAULT_REPRESENTATIVE_SIGMA2)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Ignore any stored sigma-grid cache and recompute.")
    args = parser.parse_args()

    sigma_values = _parse_sigma_values(args.sigma_values)
    results = run_section51_cluster_level(
        args.output_dir,
        cache_dir=args.cache_dir,
        grid_size=args.grid_size,
        k=args.k,
        round_digits=args.round_digits,
        sigma_values=sigma_values,
        representative_sigma2=args.representative_sigma2,
        use_cached_data=not args.no_cache,
        force_recompute=args.force_recompute,
    )
    print(f"Figures -> {args.output_dir}")
    print(f"Representative sigma^2 = {results['metadata']['representative_sigma2']:.4f}")
    print(f"Sigma grid = {results['metadata']['sigma_grid']}")


if __name__ == "__main__":
    main()

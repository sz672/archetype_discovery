from __future__ import annotations

import json
from pathlib import Path

from .example1 import run_acic_example, run_example1_simulation
from .reports import run_sigma_cluster_path_report, run_sigma_transition_report
from .theorem5 import run_theorem5_simulation


def run_sanity_check(
    output_dir: Path | str,
    *,
    include_acic: bool = False,
    example1_grid_size: int = 140,
    theorem5_grid_size: int = 50,
    report_grid_size: int = 50,
    sigma_values: list[float] | None = None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if sigma_values is None:
        sigma_values = [2e-4, 8e-4, 1e-3]

    example1_dir = output_dir / "example1"
    theorem5_dir = output_dir / "theorem5"
    transition_dir = output_dir / "sigma_transition"
    cluster_path_dir = output_dir / "sigma_cluster_path"

    example1 = run_example1_simulation(example1_dir, grid_size=example1_grid_size)
    theorem5 = run_theorem5_simulation(theorem5_dir, grid_size=theorem5_grid_size)
    sigma_transition = run_sigma_transition_report(
        transition_dir,
        grid_size=report_grid_size,
        sigma_values=sigma_values,
        representative_sigma2=1e-3,
    )
    sigma_cluster_path = run_sigma_cluster_path_report(
        cluster_path_dir,
        grid_size=report_grid_size,
        sigma_values=sigma_values,
    )

    outputs = {
        "example1": example1["metadata"]["output_files"],
        "theorem5": theorem5["metadata"]["output_files"],
        "sigma_transition": sigma_transition["metadata"]["output_files"],
        "sigma_cluster_path": sigma_cluster_path["metadata"]["output_files"],
    }

    if include_acic:
        acic_dir = output_dir / "acic"
        acic = run_acic_example(acic_dir)
        outputs["acic"] = acic["metadata"]["output_files"]

    summary = {"output_root": str(output_dir), "outputs": outputs}
    (output_dir / "sanity_check_summary.json").write_text(json.dumps(summary, indent=2))
    return summary

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import (
    PartitionResult,
    choose_highlight_phi,
    select_sigma2_for_exact_abstention,
    solve_standard_partition,
    solve_theorem5_partition,
    stable_unique_values,
)
from .plotting import (
    ABSTAIN_EDGE,
    ABSTAIN_FACE,
    draw_group_barplot,
    draw_sorted_panel,
    draw_top_view,
    plot_3d_partition,
    save_figure,
)


def make_theorem5_reference_figure(
    x,
    y,
    label_grid,
    unique_values,
    theorem_result: PartitionResult,
    highlight,
    path: Path | str,
    *,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    fig = plt.figure(figsize=(14.6, 5.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.9, 1.15], wspace=0.12)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    draw_top_view(
        ax0,
        x,
        y,
        label_grid,
        cluster_table=theorem_result.cluster_table,
        title="(a) Cluster-level abstention in X-space",
        highlight=highlight,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
        show_abstention_note=False,
        show_highlight_label=False,
    )
    draw_sorted_panel(
        ax1,
        unique_values,
        theorem_result.labels_unique,
        cluster_table=theorem_result.cluster_table,
        title=r"(b) Cluster-level abstention on sorted $\phi$",
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    return save_figure(fig, path)


def make_standard_vs_theorem5_comparison(
    unique_values,
    standard_result: PartitionResult,
    theorem_result: PartitionResult,
    path: Path | str,
    *,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    fig = plt.figure(figsize=(14.8, 10.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.45, 0.95], wspace=0.18, hspace=0.28)
    ax11 = fig.add_subplot(gs[0, 0])
    ax12 = fig.add_subplot(gs[0, 1])
    ax21 = fig.add_subplot(gs[1, 0])
    ax22 = fig.add_subplot(gs[1, 1])

    draw_sorted_panel(
        ax11,
        unique_values,
        standard_result.labels_unique,
        cluster_table=standard_result.cluster_table,
        title=r"(a) Standard $k=10$ partition on sorted $\phi$",
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    draw_sorted_panel(
        ax12,
        unique_values,
        theorem_result.labels_unique,
        cluster_table=theorem_result.cluster_table,
        title=r"(b) Cluster-level abstention on sorted $\phi$",
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    draw_group_barplot(
        ax21,
        standard_result.cluster_table,
        r"Standard $k=10$ cluster shares",
        note_abstention=False,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    draw_group_barplot(
        ax22,
        theorem_result.cluster_table,
        "Cluster shares under cluster-level abstention",
        note_abstention=False,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    return save_figure(fig, path)


def build_unit_level_table(x, y, phi, standard_result: PartitionResult, theorem_result: PartitionResult):
    standard_lookup = standard_result.cluster_table.set_index("label")["center"].to_dict()
    theorem_lookup = theorem_result.cluster_table.set_index("label")["center"].to_dict()
    return pd.DataFrame(
        {
            "grid_id": np.arange(1, len(phi) + 1),
            "x1": x.ravel(),
            "x2": y.ravel(),
            "true_phi": phi,
            "standard_k10_label": standard_result.labels_full,
            "standard_k10_center": [standard_lookup[int(label)] for label in standard_result.labels_full],
            "theorem5_k10_label": theorem_result.labels_full,
            "theorem5_k10_center": [theorem_lookup[int(label)] for label in theorem_result.labels_full],
            "theorem5_abstained_cluster": np.isin(theorem_result.labels_full, theorem_result.abstained_labels),
        }
    )


def run_theorem5_simulation(
    output_dir: Path | str,
    *,
    grid_size: int = 300,
    k: int = 10,
    target_abstained: int = 3,
    round_digits: int = 12,
    sigma2: float | None = None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-1.0, 1.0, grid_size)
    y = np.linspace(-1.0, 1.0, grid_size)
    x_grid, y_grid = np.meshgrid(x, y)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    true_phi = phi_grid.ravel()

    order, _, unique_values, counts = stable_unique_values(true_phi, round_digits=round_digits)
    sigma2_max = float((unique_values.max() - unique_values.min()) ** 2)
    highlight = choose_highlight_phi(true_phi, round_digits=round_digits)

    standard_result = solve_standard_partition(unique_values, counts, order, k)
    if sigma2 is None:
        sigma2, theorem_result, sigma2_lower, sigma2_upper = select_sigma2_for_exact_abstention(
            unique_values=unique_values,
            counts=counts,
            order=order,
            k=k,
            target_abstained=target_abstained,
            sigma2_max=sigma2_max,
        )
    else:
        theorem_result = solve_theorem5_partition(unique_values, counts, order, k, float(sigma2))
        sigma2_lower = float(sigma2)
        sigma2_upper = float(sigma2)

    theorem_grid = theorem_result.labels_full.reshape(phi_grid.shape)

    theorem_3d_path = output_dir / "simulation_true_phi_theorem5_k10_3d.png"
    theorem_reference_path = output_dir / "simulation_true_phi_theorem5_reference.png"
    theorem_compare_path = output_dir / "simulation_true_phi_theorem5_standard_vs_new_comparison.png"
    units_path = output_dir / "simulation_true_phi_theorem5_units.csv"
    theorem_clusters_path = output_dir / "simulation_true_phi_theorem5_clusters.csv"
    standard_clusters_path = output_dir / "simulation_true_phi_standard_k10_clusters.csv"
    metadata_path = output_dir / "simulation_true_phi_theorem5_metadata.json"

    plot_3d_partition(
        x_grid,
        y_grid,
        phi_grid,
        theorem_grid,
        theorem_3d_path,
        title=rf"Cluster-level abstention on true $\phi$ ($k={k}$)",
        cluster_table=theorem_result.cluster_table,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    make_theorem5_reference_figure(
        x_grid,
        y_grid,
        theorem_grid,
        unique_values,
        theorem_result,
        highlight,
        theorem_reference_path,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    make_standard_vs_theorem5_comparison(
        unique_values,
        standard_result,
        theorem_result,
        theorem_compare_path,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )

    unit_level = build_unit_level_table(x_grid, y_grid, true_phi, standard_result, theorem_result)
    unit_level.to_csv(units_path, index=False)
    standard_result.cluster_table.to_csv(standard_clusters_path, index=False)
    theorem_result.cluster_table.to_csv(theorem_clusters_path, index=False)

    metadata = {
        "grid_size": grid_size,
        "k": k,
        "target_abstained_clusters": target_abstained,
        "round_digits": round_digits,
        "n_grid_points": int(len(true_phi)),
        "n_unique_phi": int(len(unique_values)),
        "sigma2_max_range_bound": sigma2_max,
        "selected_sigma2": float(sigma2),
        "sigma2_interval_for_target": [float(sigma2_lower), float(sigma2_upper)],
        "standard_weighted_sse": float(standard_result.weighted_sse),
        "theorem5_weighted_sse": float(theorem_result.weighted_sse),
        "theorem5_objective_value": float(theorem_result.objective_value),
        "abstained_labels": theorem_result.abstained_labels,
        "output_files": {
            "theorem5_3d": str(theorem_3d_path),
            "theorem5_reference": str(theorem_reference_path),
            "standard_vs_theorem5": str(theorem_compare_path),
            "units_csv": str(units_path),
            "standard_clusters_csv": str(standard_clusters_path),
            "theorem5_clusters_csv": str(theorem_clusters_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    return {
        "x_grid": x_grid,
        "y_grid": y_grid,
        "phi_grid": phi_grid,
        "true_phi": true_phi,
        "unique_values": unique_values,
        "counts": counts,
        "standard_result": standard_result,
        "theorem_result": theorem_result,
        "highlight": highlight,
        "sigma2": sigma2,
        "sigma2_lower": sigma2_lower,
        "sigma2_upper": sigma2_upper,
        "metadata": metadata,
    }

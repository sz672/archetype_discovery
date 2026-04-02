from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import choose_highlight_phi, solve_standard_partition, solve_theorem5_partition, stable_unique_values
from .plotting import ABSTAIN_EDGE, PALETTE, save_figure
from .theorem5 import (
    build_unit_level_table,
    make_standard_vs_theorem5_comparison,
    make_theorem5_reference_figure,
)
from .plotting import plot_3d_partition


def make_sigma_path_figure(path_df: pd.DataFrame, lower_bound: float, output_path: Path | str):
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 8.4), sharex=True)
    ax1, ax2 = axes

    ax1.plot(path_df["sigma2"], path_df["abstained_count"], color="#111111", linewidth=2.2, marker="o")
    ax1.axvline(lower_bound, color="#E15759", linestyle="--", linewidth=1.3)
    ax1.set_ylabel("Abstained clusters")
    ax1.set_title(r"Number of abstained clusters across the $\sigma^2$ grid", fontsize=12)
    ax1.grid(alpha=0.25)

    ax2.plot(path_df["sigma2"], path_df["abstained_share"], color="#4E79A7", linewidth=2.2, marker="o", label="Abstained mass share")
    ax2.plot(path_df["sigma2"], path_df["weighted_sse"], color="#59A14F", linewidth=2.0, marker="o", label="Weighted SSE")
    ax2.axvline(lower_bound, color="#E15759", linestyle="--", linewidth=1.3, label=r"$(\phi_N-\phi_1)^2$")
    ax2.set_xlabel(r"$\sigma^2$")
    ax2.set_ylabel("Value")
    ax2.set_title(r"Abstained share and weighted SSE across the $\sigma^2$ grid", fontsize=12)
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, loc="best")
    fig.tight_layout()
    return save_figure(fig, output_path)


def _draw_sigma_cluster_rows(ax, unique_values, sigma_results, abstain_face: str):
    xvals = np.arange(len(unique_values))
    for row_idx, item in enumerate(sigma_results):
        result = item["result"]
        table = result.cluster_table.set_index("label")
        y = len(sigma_results) - 1 - row_idx
        for label in result.cluster_table["label"]:
            mask = result.labels_unique == label
            if not np.any(mask):
                continue
            xs = xvals[mask]
            color = PALETTE[int(label) % len(PALETTE)]
            is_abstained = bool(table.loc[int(label), "is_abstained"])
            if is_abstained:
                ax.plot(xs, np.full_like(xs, y, dtype=float), color=ABSTAIN_EDGE, linewidth=7.0, solid_capstyle="butt", zorder=2)
                ax.plot(xs, np.full_like(xs, y, dtype=float), color=abstain_face, linewidth=4.5, solid_capstyle="butt", zorder=3)
            else:
                ax.plot(xs, np.full_like(xs, y, dtype=float), color=color, linewidth=5.0, solid_capstyle="butt", zorder=3)

    ax.set_yticks(np.arange(len(sigma_results)))
    ax.set_yticklabels([f"{item['sigma2']:.4f}" for item in sigma_results[::-1]])
    ax.set_xlabel(r"Sorted-value index for $\phi$")
    ax.set_ylabel(r"$\sigma^2$")
    ax.set_title(r"Cluster paths on sorted $\phi$ across the $\sigma^2$ grid", fontsize=12)
    ax.grid(axis="x", alpha=0.18)
    ax.set_xlim(0, len(unique_values))


def _draw_sigma_summary(ax, path_df: pd.DataFrame):
    ax.plot(path_df["sigma2"], path_df["abstained_count"], marker="o", color="#111111", linewidth=2.0, label="Abstained clusters")
    ax.plot(path_df["sigma2"], path_df["abstained_share"], marker="o", color="#4E79A7", linewidth=2.0, label="Abstained mass share")
    ax.set_xlabel(r"$\sigma^2$")
    ax.set_ylabel("Count / share")
    ax.set_title(r"Abstained count and share across the $\sigma^2$ grid", fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")


def make_cluster_path_figure(unique_values, sigma_results, path_df: pd.DataFrame, output_path: Path | str, abstain_face: str = "#FFFFFF"):
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.7, 0.8], hspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    _draw_sigma_cluster_rows(ax1, unique_values, sigma_results, abstain_face=abstain_face)
    _draw_sigma_summary(ax2, path_df)
    return save_figure(fig, output_path)


def run_sigma_transition_report(
    output_dir: Path | str,
    *,
    grid_size: int = 300,
    k: int = 10,
    round_digits: int = 12,
    sigma_values: list[float] | None = None,
    representative_sigma2: float = 1e-3,
):
    if sigma_values is None:
        sigma_values = [2e-4, 3e-4, 5e-4, 8e-4, 1e-3, 1.2e-3, 1.5e-3, 2e-3]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-1.0, 1.0, grid_size)
    y = np.linspace(-1.0, 1.0, grid_size)
    x_grid, y_grid = np.meshgrid(x, y)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    true_phi = phi_grid.ravel()

    order, _, unique_values, counts = stable_unique_values(true_phi, round_digits=round_digits)
    lower_bound = float((unique_values.max() - unique_values.min()) ** 2)
    highlight = choose_highlight_phi(true_phi, round_digits=round_digits)
    standard_result = solve_standard_partition(unique_values, counts, order, k)

    rows = []
    representative_result = None
    for sigma2 in sigma_values:
        theorem_result = solve_theorem5_partition(unique_values, counts, order, k, float(sigma2))
        abstained_share = float(theorem_result.cluster_table.loc[theorem_result.cluster_table["is_abstained"], "share"].sum())
        rows.append(
            {
                "sigma2": float(sigma2),
                "sigma2_multiple_of_bound": float(sigma2 / lower_bound),
                "abstained_count": int(len(theorem_result.abstained_labels)),
                "abstained_labels": ",".join(str(v) for v in theorem_result.abstained_labels),
                "abstained_share": abstained_share,
                "objective_value": float(theorem_result.objective_value),
                "weighted_sse": float(theorem_result.weighted_sse),
            }
        )
        if abs(float(sigma2) - representative_sigma2) < 1e-18:
            representative_result = theorem_result

    if representative_result is None:
        representative_result = solve_theorem5_partition(unique_values, counts, order, k, float(representative_sigma2))

    path_df = pd.DataFrame(rows)
    representative_grid = representative_result.labels_full.reshape(phi_grid.shape)

    reference_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_reference.png"
    comparison_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_comparison.png"
    sigma_curve_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_curve.png"
    theorem_3d_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_3d.png"
    sigma_csv_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_grid.csv"
    clusters_csv_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_clusters.csv"
    units_csv_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_units.csv"
    metadata_path = output_dir / "simulation_true_phi_theorem5_sigma_transition_metadata.json"

    grey_face = "#D9D9D9"
    grey_edge = "#666666"
    plot_3d_partition(
        x_grid,
        y_grid,
        phi_grid,
        representative_grid,
        theorem_3d_path,
        title=rf"Cluster-level abstention on true $\phi$ ($\sigma^2={representative_sigma2:.4f}$)",
        cluster_table=representative_result.cluster_table,
        abstain_face=grey_face,
        abstain_edge=grey_edge,
    )
    make_theorem5_reference_figure(
        x_grid,
        y_grid,
        representative_grid,
        unique_values,
        representative_result,
        highlight,
        reference_path,
        abstain_face=grey_face,
        abstain_edge=grey_edge,
    )
    make_standard_vs_theorem5_comparison(
        unique_values,
        standard_result,
        representative_result,
        comparison_path,
        abstain_face=grey_face,
        abstain_edge=grey_edge,
    )
    make_sigma_path_figure(path_df, lower_bound, sigma_curve_path)

    path_df.to_csv(sigma_csv_path, index=False)
    representative_result.cluster_table.to_csv(clusters_csv_path, index=False)
    build_unit_level_table(x_grid, y_grid, true_phi, standard_result, representative_result).to_csv(units_csv_path, index=False)

    metadata = {
        "grid_size": grid_size,
        "k": k,
        "round_digits": round_digits,
        "n_grid_points": int(len(true_phi)),
        "n_unique_phi": int(len(unique_values)),
        "sigma2_lower_bound": float(lower_bound),
        "representative_sigma2": float(representative_sigma2),
        "representative_abstained_labels": representative_result.abstained_labels,
        "representative_abstained_share": float(representative_result.cluster_table.loc[representative_result.cluster_table["is_abstained"], "share"].sum()),
        "sigma_grid": sigma_values,
        "output_files": {
            "reference_plot": str(reference_path),
            "comparison_plot": str(comparison_path),
            "sigma_curve_plot": str(sigma_curve_path),
            "theorem5_3d_plot": str(theorem_3d_path),
            "sigma_grid_csv": str(sigma_csv_path),
            "clusters_csv": str(clusters_csv_path),
            "units_csv": str(units_csv_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {"path_df": path_df, "metadata": metadata, "representative_result": representative_result}


def run_sigma_cluster_path_report(
    output_dir: Path | str,
    *,
    grid_size: int = 300,
    k: int = 10,
    round_digits: int = 12,
    sigma_values: list[float] | None = None,
):
    if sigma_values is None:
        sigma_values = [2e-4, 3e-4, 5e-4, 8e-4, 1e-3, 1.2e-3, 1.5e-3, 2e-3]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-1.0, 1.0, grid_size)
    y = np.linspace(-1.0, 1.0, grid_size)
    x_grid, y_grid = np.meshgrid(x, y)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    true_phi = phi_grid.ravel()

    order, _, unique_values, counts = stable_unique_values(true_phi, round_digits=round_digits)
    lower_bound = float((unique_values.max() - unique_values.min()) ** 2)
    standard_result = solve_standard_partition(unique_values, counts, order, k)

    sigma_results = []
    rows = []
    for sigma2 in sigma_values:
        theorem_result = solve_theorem5_partition(unique_values, counts, order, k, float(sigma2))
        abstained_share = float(theorem_result.cluster_table.loc[theorem_result.cluster_table["is_abstained"], "share"].sum())
        sigma_results.append(
            {
                "sigma2": float(sigma2),
                "result": theorem_result,
                "abstained_labels": theorem_result.abstained_labels,
            }
        )
        rows.append(
            {
                "sigma2": float(sigma2),
                "sigma2_multiple_of_bound": float(sigma2 / lower_bound),
                "abstained_count": int(len(theorem_result.abstained_labels)),
                "abstained_labels": ",".join(str(v) for v in theorem_result.abstained_labels),
                "abstained_share": abstained_share,
                "weighted_sse": float(theorem_result.weighted_sse),
                "objective_value": float(theorem_result.objective_value),
            }
        )

    path_df = pd.DataFrame(rows)
    cluster_path_png = output_dir / "simulation_true_phi_theorem5_sigma_cluster_path.png"
    comparison_png = output_dir / "simulation_true_phi_theorem5_sigma_cluster_path_comparison.png"
    grid_csv = output_dir / "simulation_true_phi_theorem5_sigma_cluster_path_grid.csv"
    metadata_path = output_dir / "simulation_true_phi_theorem5_sigma_cluster_path_metadata.json"
    units_csv = output_dir / "simulation_true_phi_theorem5_sigma_cluster_path_units.csv"

    make_cluster_path_figure(unique_values, sigma_results, path_df, cluster_path_png)
    make_standard_vs_theorem5_comparison(unique_values, standard_result, sigma_results[-1]["result"], comparison_png)
    path_df.to_csv(grid_csv, index=False)
    representative_result = sigma_results[4]["result"] if len(sigma_results) > 4 else sigma_results[-1]["result"]
    build_unit_level_table(x_grid, y_grid, true_phi, standard_result, representative_result).to_csv(units_csv, index=False)

    metadata = {
        "grid_size": grid_size,
        "k": k,
        "round_digits": round_digits,
        "n_grid_points": int(len(true_phi)),
        "n_unique_phi": int(len(unique_values)),
        "sigma2_lower_bound": float(lower_bound),
        "sigma_grid": sigma_values,
        "output_files": {
            "cluster_path_plot": str(cluster_path_png),
            "comparison_plot": str(comparison_png),
            "sigma_grid_csv": str(grid_csv),
            "units_csv": str(units_csv),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {"path_df": path_df, "metadata": metadata}

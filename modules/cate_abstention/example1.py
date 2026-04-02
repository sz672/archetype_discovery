from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .core import compress_to_unique_phi, dp_partition
from .plotting import (
    draw_scatter_partition,
    draw_sorted_panel,
    draw_top_view,
    make_3d_top_view_figure,
    make_two_panel_figure,
    plot_3d_partition,
    plot_cluster_mass,
    plot_cluster_variance_bubble,
    plot_scatter_partition,
    plot_sorted,
    plot_top_view,
    write_cluster_mass_summary,
)


def find_acic(project_root: Path | None = None):
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    candidates = [
        root / "data" / "acic_2016" / "mu.csv",
        root / "3Data" / "acic_2016" / "mu.csv",
        Path("/Users/hmyu/Projects/kmeans/data/acic_2016/mu.csv"),
        Path("data/acic_2016/mu.csv"),
    ]
    for mu_path in candidates:
        if mu_path.exists():
            x_path = mu_path.parent / "x.csv"
            if x_path.exists():
                return mu_path, x_path
    raise FileNotFoundError("Could not locate ACIC 2016 `mu.csv` and `x.csv`.")


def _latex_col(name: str):
    match = re.match(r"^([a-zA-Z])_(\d+)$", name)
    if match:
        return rf"${match.group(1)}_{match.group(2)}$"
    return name


def pick_cont(x_path: Path):
    x_raw = pd.read_csv(x_path, header=0)
    cols = []
    for column in x_raw.columns:
        values = pd.to_numeric(x_raw[column], errors="coerce")
        if values.notna().sum() > 0.9 * len(x_raw) and values.dropna().nunique() > 10:
            cols.append((column, values.to_numpy()))
        if len(cols) == 2:
            break
    if len(cols) < 2:
        raise ValueError("Need at least 2 continuous covariates in the ACIC design matrix.")
    name1, value1 = cols[0]
    name2, value2 = cols[1]
    return value1, value2, _latex_col(str(name1)), _latex_col(str(name2)), np.isfinite(value1) & np.isfinite(value2)


def write_stats(path: Path | str, blocks):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        handle.write("=" * 60 + "\n")
        handle.write("Section 5.1 — DP k-means via Bruce (1965)\n")
        handle.write("Algorithm: weighted 1D dynamic programming partition\n")
        handle.write("Objective: sum p_i (phi_i - mu_k)^2 on unique sorted values\n")
        handle.write("=" * 60 + "\n\n")
        for name, block in blocks:
            handle.write(f"--- {name} ---\n")
            handle.write(f"  |X|      = {block['ds']:,}\n")
            handle.write(f"  N        = {block['np_']:,}\n")
            handle.write(f"  K        = {block['K']}\n")
            handle.write(f"  Oracle loss = {block['sse']:.6f}\n")
            if block.get("rt") is not None:
                handle.write(f"  runtime  = {block['rt']:.4f} s\n")
            handle.write("\n")
    return output_path


def run_example1_simulation(
    output_dir: Path | str,
    *,
    k: int = 10,
    grid_size: int = 300,
    round_digits: int = 12,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-1, 1, grid_size)
    y = np.linspace(-1, 1, grid_size)
    x_grid, y_grid = np.meshgrid(x, y)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    values = phi_grid.ravel()

    result = dp_partition(values, k, round_digits=round_digits)
    label_grid = result.labels_full.reshape(phi_grid.shape)
    unique_values, _, labels_unique = compress_to_unique_phi(values, result.labels_sorted, round_digits=round_digits)

    plot_3d_partition(x_grid, y_grid, phi_grid, label_grid, output_dir / "simulation_3d.png", k=k)
    plot_top_view(x_grid, y_grid, label_grid, output_dir / "simulation_top_view.png", k=k)
    plot_sorted(
        unique_values,
        labels_unique,
        output_dir / "simulation_sorted.png",
        centers=result.centers,
        ylabel=r"$\phi(x_1,x_2)$",
    )
    make_two_panel_figure(
        lambda ax: draw_top_view(ax, x_grid, y_grid, label_grid, k=k),
        lambda ax: draw_sorted_panel(ax, unique_values, labels_unique, centers=result.centers, ylabel=r"$\phi(x_1,x_2)$"),
        output_dir / "simulation_top_view_sorted.png",
        left_panel_title="(a) Archetype sets in X-space",
        right_panel_title=r"(b) Sorted values of $\phi$",
    )
    make_3d_top_view_figure(x_grid, y_grid, phi_grid, label_grid, output_dir / "simulation_3d_top_view.png", k=k)
    plot_cluster_mass(
        result.labels_full,
        result.centers,
        output_dir / "simulation_cluster_mass.png",
        title="Cluster percentages",
        as_percentage=True,
        y_max=0.20,
    )
    plot_cluster_variance_bubble(
        result.cluster_table,
        output_dir / "simulation_cluster_variance_bubble.png",
        title="Within-cluster variance by cluster",
    )
    write_cluster_mass_summary(output_dir / "simulation_cluster_mass.txt", result.labels_full, result.centers, "Simulation cluster-mass summary")

    output_files = {
        "simulation_3d": str(output_dir / "simulation_3d.png"),
        "simulation_top_view": str(output_dir / "simulation_top_view.png"),
        "simulation_sorted": str(output_dir / "simulation_sorted.png"),
        "simulation_top_view_sorted": str(output_dir / "simulation_top_view_sorted.png"),
        "simulation_3d_top_view": str(output_dir / "simulation_3d_top_view.png"),
        "simulation_cluster_mass": str(output_dir / "simulation_cluster_mass.png"),
        "simulation_cluster_variance_bubble": str(output_dir / "simulation_cluster_variance_bubble.png"),
        "simulation_cluster_mass_txt": str(output_dir / "simulation_cluster_mass.txt"),
    }

    stats = {
        "ds": phi_grid.size,
        "np_": result.n_unique,
        "K": k,
        "sse": result.weighted_sse,
        "rt": result.runtime_core,
    }
    write_stats(output_dir / "stats.txt", [("Example 1 (simulation)", stats)])

    metadata = {
        "grid_size": grid_size,
        "k": k,
        "round_digits": round_digits,
        "n_grid_points": int(phi_grid.size),
        "n_unique_phi": int(result.n_unique),
        "weighted_sse": float(result.weighted_sse),
        "output_files": output_files,
    }
    (output_dir / "simulation_metadata.json").write_text(json.dumps(metadata, indent=2))
    return {
        "x_grid": x_grid,
        "y_grid": y_grid,
        "phi_grid": phi_grid,
        "unique_values": unique_values,
        "labels_unique": labels_unique,
        "result": result,
        "metadata": metadata,
    }


def run_acic_example(
    output_dir: Path | str,
    *,
    k: int = 10,
    round_digits: int = 12,
    mu_path: Path | None = None,
    x_path: Path | None = None,
    project_root: Path | None = None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if mu_path is None or x_path is None:
        mu_path, x_path = find_acic(project_root=project_root)
    mu = pd.read_csv(mu_path, header=0).to_numpy(float)
    tau = mu[:, 1] - mu[:, 0]
    x1, x2, x1_name, x2_name, finite_mask = pick_cont(x_path)
    keep = np.isfinite(tau) & finite_mask
    tau = tau[keep]
    x1 = x1[keep]
    x2 = x2[keep]

    result = dp_partition(tau, k, round_digits=round_digits)
    unique_values, _, labels_unique = compress_to_unique_phi(tau, result.labels_sorted, round_digits=round_digits)

    plot_scatter_partition(
        x1,
        x2,
        result.labels_full,
        output_dir / "acic_top_view.png",
        k=k,
        xlabel=x1_name,
        ylabel=x2_name,
    )
    plot_sorted(
        unique_values,
        labels_unique,
        output_dir / "acic_sorted.png",
        centers=result.centers,
        ylabel=r"$\phi=\mu_1-\mu_0$",
    )
    make_two_panel_figure(
        lambda ax: draw_scatter_partition(ax, x1, x2, result.labels_full, k, x1_name, x2_name),
        lambda ax: draw_sorted_panel(ax, unique_values, labels_unique, centers=result.centers, ylabel=r"$\phi=\mu_1-\mu_0$"),
        output_dir / "acic_top_view_sorted.png",
        left_panel_title="(a) Archetype sets in X-space",
        right_panel_title=r"(b) Sorted values of $\phi$",
    )
    plot_cluster_mass(result.labels_full, result.centers, output_dir / "acic_cluster_mass.png")
    write_cluster_mass_summary(output_dir / "acic_cluster_mass.txt", result.labels_full, result.centers, "ACIC cluster-mass summary")

    metadata = {
        "k": k,
        "round_digits": round_digits,
        "n_points": int(len(tau)),
        "n_unique_phi": int(result.n_unique),
        "weighted_sse": float(result.weighted_sse),
        "output_files": {
            "acic_top_view": str(output_dir / "acic_top_view.png"),
            "acic_sorted": str(output_dir / "acic_sorted.png"),
            "acic_top_view_sorted": str(output_dir / "acic_top_view_sorted.png"),
            "acic_cluster_mass": str(output_dir / "acic_cluster_mass.png"),
            "acic_cluster_mass_txt": str(output_dir / "acic_cluster_mass.txt"),
        },
    }
    (output_dir / "acic_metadata.json").write_text(json.dumps(metadata, indent=2))
    return {
        "tau": tau,
        "result": result,
        "unique_values": unique_values,
        "labels_unique": labels_unique,
        "metadata": metadata,
    }

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .core import (
    HAS_NUMBA,
    PartitionResult,
    build_cluster_table,
    solve_standard_partition,
    solve_theorem5_partition,
    stable_unique_values,
)
from .plotting import (
    ABSTAIN_EDGE,
    PALETTE,
    draw_group_barplot,
    draw_sorted_panel,
    draw_top_view,
    plot_3d_partition,
    save_figure,
)


DEFAULT_SIGMA_GRID = [2e-4, 3e-4, 5e-4, 8e-4, 1e-3, 1.2e-3, 1.5e-3, 2e-3]
DEFAULT_REPRESENTATIVE_SIGMA2 = 1e-3
LIGHT_GREY_FACE = "#D9D9D9"
LIGHT_GREY_EDGE = "#666666"


def _cache_paths(cache_dir: Path):
    return {
        "arrays": cache_dir / "section51_sigma_grid_cache.npz",
        "summary": cache_dir / "section51_sigma_grid_summary.csv",
        "metadata": cache_dir / "section51_sigma_grid_metadata.json",
    }


def _output_paths(output_dir: Path):
    outputs_dir = output_dir / "outputs"
    return {
        "root": outputs_dir,
        "theorem5_3d": outputs_dir / "section51_theorem5_3d.png",
        "reference": outputs_dir / "section51_reference.png",
        "comparison": outputs_dir / "section51_standard_vs_theorem5.png",
        "cluster_path": outputs_dir / "section51_cluster_path.png",
        "metadata": output_dir / "section51_cluster_level_metadata.json",
    }


def _config_matches(
    metadata: dict,
    *,
    grid_size: int,
    k: int,
    round_digits: int,
    sigma_values: list[float],
    representative_sigma2: float,
) -> bool:
    if int(metadata.get("grid_size", -1)) != int(grid_size):
        return False
    if int(metadata.get("k", -1)) != int(k):
        return False
    if int(metadata.get("round_digits", -1)) != int(round_digits):
        return False
    cached_sigma = [float(value) for value in metadata.get("sigma_grid", [])]
    if len(cached_sigma) != len(sigma_values):
        return False
    if not np.allclose(cached_sigma, sigma_values, atol=0.0, rtol=0.0):
        return False
    if not np.isclose(float(metadata.get("representative_sigma2", np.nan)), representative_sigma2):
        return False
    return True


def _reconstruct_partition_result(
    unique_values: np.ndarray,
    counts: np.ndarray,
    labels_unique: np.ndarray,
    labels_full: np.ndarray,
    centers: np.ndarray,
    *,
    sigma2: float | None,
) -> PartitionResult:
    labels_unique = np.asarray(labels_unique, dtype=int)
    counts = np.asarray(counts, dtype=int)
    labels_sorted = np.repeat(labels_unique, counts)
    labels_full = np.asarray(labels_full, dtype=int)
    centers = np.asarray(centers, dtype=float)
    cluster_table = build_cluster_table(unique_values, counts, labels_unique, centers, sigma2=sigma2)
    abstained_labels = cluster_table.loc[cluster_table["is_abstained"], "label"].astype(int).tolist()
    return PartitionResult(
        labels_unique=labels_unique,
        labels_sorted=labels_sorted,
        labels_full=labels_full,
        centers=centers,
        objective_value=float(cluster_table["objective_contribution"].sum()),
        weighted_sse=float(cluster_table["segment_sse"].sum()),
        cluster_table=cluster_table,
        abstained_labels=abstained_labels,
        n_unique=len(unique_values),
    )


def _build_runtime_cache(
    *,
    x_values: np.ndarray,
    y_values: np.ndarray,
    unique_values: np.ndarray,
    counts: np.ndarray,
    sigma_values: np.ndarray,
    standard_result: PartitionResult,
    sigma_results: list[PartitionResult],
    path_df: pd.DataFrame,
    lower_bound: float,
    representative_sigma2: float,
) -> dict:
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    return {
        "x_values": x_values,
        "y_values": y_values,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "phi_grid": phi_grid,
        "unique_values": unique_values,
        "counts": counts,
        "sigma_values": sigma_values,
        "lower_bound": float(lower_bound),
        "representative_sigma2": float(representative_sigma2),
        "standard_result": standard_result,
        "sigma_results": sigma_results,
        "path_df": path_df,
        "cache_hit": False,
    }


def _compute_sigma_grid_cache(
    cache_dir: Path,
    *,
    grid_size: int,
    k: int,
    round_digits: int,
    sigma_values: list[float],
    representative_sigma2: float,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = _cache_paths(cache_dir)

    x_values = np.linspace(-1.0, 1.0, grid_size)
    y_values = np.linspace(-1.0, 1.0, grid_size)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    phi_grid = np.exp(-(x_grid**2 + y_grid**2))
    true_phi = phi_grid.ravel()

    order, _, unique_values, counts = stable_unique_values(true_phi, round_digits=round_digits)
    lower_bound = float((unique_values.max() - unique_values.min()) ** 2)

    standard_result = solve_standard_partition(unique_values, counts, order, k)
    sigma_results: list[PartitionResult] = []
    rows = []
    for sigma2 in sigma_values:
        theorem_result = solve_theorem5_partition(unique_values, counts, order, k, float(sigma2))
        sigma_results.append(theorem_result)
        abstained_share = float(theorem_result.cluster_table.loc[theorem_result.cluster_table["is_abstained"], "share"].sum())
        rows.append(
            {
                "sigma2": float(sigma2),
                "sigma2_multiple_of_bound": float(sigma2 / lower_bound),
                "abstained_count": int(len(theorem_result.abstained_labels)),
                "abstained_labels": ",".join(str(v) for v in theorem_result.abstained_labels) if theorem_result.abstained_labels else "none",
                "abstained_share": abstained_share,
                "weighted_sse": float(theorem_result.weighted_sse),
                "objective_value": float(theorem_result.objective_value),
            }
        )

    theorem_labels_unique = np.stack([result.labels_unique.astype(np.int16) for result in sigma_results], axis=0)
    theorem_labels_full = np.stack([result.labels_full.astype(np.int16) for result in sigma_results], axis=0)
    theorem_centers = np.stack([result.centers for result in sigma_results], axis=0)
    sigma_array = np.asarray(sigma_values, dtype=float)

    np.savez_compressed(
        paths["arrays"],
        x_values=x_values,
        y_values=y_values,
        unique_values=unique_values,
        counts=counts.astype(np.int32),
        sigma_values=sigma_array,
        standard_labels_unique=standard_result.labels_unique.astype(np.int16),
        standard_labels_full=standard_result.labels_full.astype(np.int16),
        standard_centers=standard_result.centers.astype(float),
        theorem_labels_unique=theorem_labels_unique,
        theorem_labels_full=theorem_labels_full,
        theorem_centers=theorem_centers.astype(float),
    )

    path_df = pd.DataFrame(rows)
    path_df.to_csv(paths["summary"], index=False)

    metadata = {
        "grid_size": int(grid_size),
        "k": int(k),
        "round_digits": int(round_digits),
        "n_grid_points": int(true_phi.size),
        "n_unique_phi": int(len(unique_values)),
        "sigma2_lower_bound": float(lower_bound),
        "sigma_grid": [float(value) for value in sigma_values],
        "representative_sigma2": float(representative_sigma2),
        "cache_files": {
            "arrays": str(paths["arrays"]),
            "summary": str(paths["summary"]),
        },
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2))

    return _build_runtime_cache(
        x_values=x_values,
        y_values=y_values,
        unique_values=unique_values,
        counts=counts,
        sigma_values=sigma_array,
        standard_result=standard_result,
        sigma_results=sigma_results,
        path_df=path_df,
        lower_bound=lower_bound,
        representative_sigma2=representative_sigma2,
    )


def _load_sigma_grid_cache(cache_dir: Path) -> dict:
    paths = _cache_paths(cache_dir)
    arrays = np.load(paths["arrays"])
    path_df = pd.read_csv(paths["summary"])
    metadata = json.loads(paths["metadata"].read_text())

    unique_values = arrays["unique_values"].astype(float)
    counts = arrays["counts"].astype(int)
    sigma_values = arrays["sigma_values"].astype(float)

    standard_result = _reconstruct_partition_result(
        unique_values,
        counts,
        arrays["standard_labels_unique"],
        arrays["standard_labels_full"],
        arrays["standard_centers"],
        sigma2=None,
    )

    sigma_results = []
    for idx, sigma2 in enumerate(sigma_values):
        sigma_results.append(
            _reconstruct_partition_result(
                unique_values,
                counts,
                arrays["theorem_labels_unique"][idx],
                arrays["theorem_labels_full"][idx],
                arrays["theorem_centers"][idx],
                sigma2=float(sigma2),
            )
        )

    return _build_runtime_cache(
        x_values=arrays["x_values"].astype(float),
        y_values=arrays["y_values"].astype(float),
        unique_values=unique_values,
        counts=counts,
        sigma_values=sigma_values,
        standard_result=standard_result,
        sigma_results=sigma_results,
        path_df=path_df,
        lower_bound=float(metadata["sigma2_lower_bound"]),
        representative_sigma2=float(metadata["representative_sigma2"]),
    )


def load_or_compute_section51_sigma_grid(
    cache_dir: Path | str,
    *,
    grid_size: int = 300,
    k: int = 10,
    round_digits: int = 12,
    sigma_values: list[float] | None = None,
    representative_sigma2: float = DEFAULT_REPRESENTATIVE_SIGMA2,
    use_cached_data: bool = True,
    force_recompute: bool = False,
) -> dict:
    sigma_values = DEFAULT_SIGMA_GRID.copy() if sigma_values is None else [float(value) for value in sigma_values]
    cache_dir = Path(cache_dir)
    paths = _cache_paths(cache_dir)

    cache_exists = all(path.exists() for path in paths.values())
    if use_cached_data and cache_exists and not force_recompute:
        metadata = json.loads(paths["metadata"].read_text())
        if _config_matches(
            metadata,
            grid_size=grid_size,
            k=k,
            round_digits=round_digits,
            sigma_values=sigma_values,
            representative_sigma2=representative_sigma2,
        ):
            cache = _load_sigma_grid_cache(cache_dir)
            cache["cache_hit"] = True
            return cache

    if not HAS_NUMBA and grid_size > 80:
        raise RuntimeError(
            "No matching cached sigma-grid data was found, and numba is unavailable in this interpreter. "
            "Build the cache once with a numba-enabled Python, then rerun to use the stored data."
        )

    return _compute_sigma_grid_cache(
        cache_dir,
        grid_size=grid_size,
        k=k,
        round_digits=round_digits,
        sigma_values=sigma_values,
        representative_sigma2=representative_sigma2,
    )


def _sigma_index(sigma_values: np.ndarray, representative_sigma2: float) -> int:
    matches = np.flatnonzero(np.isclose(sigma_values, representative_sigma2))
    if matches.size == 0:
        raise ValueError(f"Representative sigma^2={representative_sigma2} is not present in the sigma grid.")
    return int(matches[0])


def make_section51_reference_figure(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    theorem_grid: np.ndarray,
    unique_values: np.ndarray,
    theorem_result: PartitionResult,
    output_path: Path | str,
):
    fig = plt.figure(figsize=(14.6, 5.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.9, 1.15], wspace=0.12)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    draw_top_view(
        ax0,
        x_grid,
        y_grid,
        theorem_grid,
        cluster_table=theorem_result.cluster_table,
        title="(a) Archetype sets in X-space",
        highlight=None,
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
        show_abstention_note=False,
        show_highlight_label=False,
    )
    draw_sorted_panel(
        ax1,
        unique_values,
        theorem_result.labels_unique,
        cluster_table=theorem_result.cluster_table,
        title=r"(b) Sorted values of $\phi$",
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
        show_abstained_centers=False,
    )
    return save_figure(fig, output_path)


def make_section51_comparison_figure(
    unique_values: np.ndarray,
    standard_result: PartitionResult,
    theorem_result: PartitionResult,
    output_path: Path | str,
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
        title=r"(a) Sorted values of $\phi$ with $k=10$ and no abstention",
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
    )
    draw_sorted_panel(
        ax12,
        unique_values,
        theorem_result.labels_unique,
        cluster_table=theorem_result.cluster_table,
        title=r"(b) Sorted values of $\phi$ with $k=10$ and cluster-level abstention",
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
        show_abstained_centers=False,
    )
    draw_group_barplot(
        ax21,
        standard_result.cluster_table,
        r"(c) Cluster percentages with $k=10$ and no abstention",
        note_abstention=False,
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
        as_percentage=True,
        y_max=0.20,
        xlabel="Cluster index",
        numeric_xlabels=True,
    )
    draw_group_barplot(
        ax22,
        theorem_result.cluster_table,
        r"(d) Cluster percentages with $k=10$ and cluster-level abstention",
        note_abstention=False,
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
        as_percentage=True,
        y_max=0.30,
        xlabel="Cluster index",
        numeric_xlabels=True,
    )
    return save_figure(fig, output_path)


def _draw_section51_sigma_cluster_rows(ax, unique_values, sigma_results):
    xvals = np.arange(len(unique_values))
    for row_idx, item in enumerate(sigma_results):
        result = item["result"]
        table = result.cluster_table.set_index("label")
        y = row_idx
        for label in result.cluster_table["label"]:
            mask = result.labels_unique == label
            if not np.any(mask):
                continue
            xs = xvals[mask]
            color = PALETTE[int(label) % len(PALETTE)]
            is_abstained = bool(table.loc[int(label), "is_abstained"])
            if is_abstained:
                ax.plot(xs, np.full_like(xs, y, dtype=float), color=ABSTAIN_EDGE, linewidth=7.0, solid_capstyle="butt", zorder=2)
                ax.plot(xs, np.full_like(xs, y, dtype=float), color="#FFFFFF", linewidth=4.5, solid_capstyle="butt", zorder=3)
            else:
                ax.plot(xs, np.full_like(xs, y, dtype=float), color=color, linewidth=5.0, solid_capstyle="butt", zorder=3)

    ax.set_yticks(np.arange(len(sigma_results)))
    ax.set_yticklabels([f"{item['sigma2']:.4f}" for item in sigma_results])
    ax.set_xlabel(r"Sorted-value index for $\phi$")
    ax.set_ylabel(r"$\sigma^2$")
    ax.set_title(
        r"Solution of the archetype discovery problem with $k=10$, abstention cost from 0.0002 to 0.002",
        fontsize=12,
    )
    ax.grid(axis="x", alpha=0.18)
    ax.set_xlim(0, len(unique_values) - 1)


def _draw_section51_sigma_summary(ax, path_df: pd.DataFrame):
    ax.plot(path_df["sigma2"], path_df["abstained_share"], marker="o", color="#4E79A7", linewidth=2.0)
    ax.set_xlabel(r"$\sigma^2$")
    ax.set_ylabel("Abstained percentage")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ymax = max(float(path_df["abstained_share"].max()) * 1.08, 0.05)
    ax.set_ylim(0.0, ymax)
    ax.set_title(r"Abstained percentage over the abstention-cost grid", fontsize=12)
    ax.grid(alpha=0.25)


def make_section51_cluster_path_figure(
    unique_values: np.ndarray,
    sigma_results: list[dict],
    path_df: pd.DataFrame,
    output_path: Path | str,
):
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.7, 0.8], hspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    _draw_section51_sigma_cluster_rows(ax1, unique_values, sigma_results)
    _draw_section51_sigma_summary(ax2, path_df)
    return save_figure(fig, output_path)


def run_section51_cluster_level(
    output_dir: Path | str,
    *,
    cache_dir: Path | str | None = None,
    grid_size: int = 300,
    k: int = 10,
    round_digits: int = 12,
    sigma_values: list[float] | None = None,
    representative_sigma2: float = DEFAULT_REPRESENTATIVE_SIGMA2,
    use_cached_data: bool = True,
    force_recompute: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "data" if cache_dir is None else Path(cache_dir)
    sigma_values = DEFAULT_SIGMA_GRID.copy() if sigma_values is None else [float(value) for value in sigma_values]

    cache = load_or_compute_section51_sigma_grid(
        cache_dir,
        grid_size=grid_size,
        k=k,
        round_digits=round_digits,
        sigma_values=sigma_values,
        representative_sigma2=representative_sigma2,
        use_cached_data=use_cached_data,
        force_recompute=force_recompute,
    )

    representative_idx = _sigma_index(cache["sigma_values"], representative_sigma2)
    representative_result = cache["sigma_results"][representative_idx]
    theorem_grid = representative_result.labels_full.reshape(cache["phi_grid"].shape)

    output_paths = _output_paths(output_dir)
    output_paths["root"].mkdir(parents=True, exist_ok=True)

    plot_3d_partition(
        cache["x_grid"],
        cache["y_grid"],
        cache["phi_grid"],
        theorem_grid,
        output_paths["theorem5_3d"],
        title=rf"3D partition under cluster-level abstention, $k={k}$, $\sigma^2={representative_sigma2:.4f}$",
        cluster_table=representative_result.cluster_table,
        abstain_face=LIGHT_GREY_FACE,
        abstain_edge=LIGHT_GREY_EDGE,
    )
    make_section51_reference_figure(
        cache["x_grid"],
        cache["y_grid"],
        theorem_grid,
        cache["unique_values"],
        representative_result,
        output_paths["reference"],
    )
    make_section51_comparison_figure(
        cache["unique_values"],
        cache["standard_result"],
        representative_result,
        output_paths["comparison"],
    )
    sigma_rows = [
        {"sigma2": float(sigma2), "result": result}
        for sigma2, result in zip(cache["sigma_values"], cache["sigma_results"])
    ]
    make_section51_cluster_path_figure(
        cache["unique_values"],
        sigma_rows,
        cache["path_df"],
        output_paths["cluster_path"],
    )

    metadata = {
        "grid_size": int(grid_size),
        "k": int(k),
        "round_digits": int(round_digits),
        "representative_sigma2": float(representative_sigma2),
        "sigma_grid": [float(value) for value in sigma_values],
        "used_cached_data": bool(cache["cache_hit"]),
        "cache_dir": str(cache_dir),
        "cache_files": {name: str(path) for name, path in _cache_paths(cache_dir).items()},
        "output_files": {
            "theorem5_3d": str(output_paths["theorem5_3d"]),
            "reference": str(output_paths["reference"]),
            "comparison": str(output_paths["comparison"]),
            "cluster_path": str(output_paths["cluster_path"]),
        },
    }
    output_paths["metadata"].write_text(json.dumps(metadata, indent=2))

    return {
        "cache": cache,
        "metadata": metadata,
        "representative_result": representative_result,
    }

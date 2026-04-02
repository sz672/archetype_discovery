from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from .core import cluster_shares


PALETTE = [
    "#4E79A7",
    "#E15759",
    "#59A14F",
    "#B07AA1",
    "#F28E2B",
    "#76B7B2",
    "#EDC948",
    "#9C755F",
    "#FF9DA7",
    "#86BCB6",
    "#A0CBE8",
    "#FFBE7D",
    "#BAB0AC",
    "#499894",
    "#D37295",
]
ABSTAIN_FACE = "#FFFFFF"
ABSTAIN_EDGE = "#111111"


def save_figure(fig, path: Path | str, dpi: int = 180):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def color_cycle(k: int):
    if k <= len(PALETTE):
        return PALETTE[:k]
    cmap = plt.get_cmap("tab20")
    return [cmap(value) for value in np.linspace(0.02, 0.98, k)]


def set_unit_square_ticks(ax):
    ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(v) for v in ticks])
    ax.set_yticklabels([str(v) for v in ticks])


def select_indices(n: int, max_points: int = 9000):
    if n <= max_points:
        return slice(None)
    step = int(np.ceil(n / max_points))
    return np.arange(0, n, step, dtype=int)


def downsample_grid(*arrays: np.ndarray, max_points: int = 9000):
    if not arrays:
        return ()
    step = max(1, int(np.ceil(np.sqrt(arrays[0].size / max_points))))
    return tuple(array[::step, ::step] for array in arrays)


def abstention_note_label(abstain_face: str = ABSTAIN_FACE) -> str:
    face = abstain_face.lower()
    if face in {"#ffffff", "white"}:
        return "White (outlined)"
    if face in {"#d9d9d9", "#dddddd", "#d3d3d3", "lightgrey", "lightgray"}:
        return "Light grey"
    return "Abstained"


def add_circle(ax, radius: float, color: str, lw: float = 1.8, alpha: float = 0.95):
    ax.add_patch(Circle((0.0, 0.0), radius, fill=False, color=color, linewidth=lw, alpha=alpha))


def _outline_style(is_abstained: bool, color: str, abstain_face: str, abstain_edge: str):
    if is_abstained:
        return {"facecolors": abstain_face, "edgecolors": abstain_edge, "linewidths": 1.0}
    return {"facecolors": color, "edgecolors": "none", "linewidths": 0.0}


def draw_top_view(
    ax,
    x,
    y,
    label_grid,
    *,
    title: str | None = None,
    k: int | None = None,
    cluster_table: pd.DataFrame | None = None,
    highlight=None,
    point_size: float = 14.0,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
    show_abstention_note: bool = False,
    show_highlight_label: bool = False,
):
    xs, ys, gs = downsample_grid(x, y, label_grid, max_points=12000)
    if cluster_table is None:
        if k is None:
            k = int(np.max(label_grid)) + 1
        labels = list(range(k))
        abstained = set()
    else:
        labels = cluster_table["label"].astype(int).tolist()
        abstained = set(cluster_table.loc[cluster_table["is_abstained"], "label"].astype(int))

    for label in labels:
        mask = gs == label
        if not np.any(mask):
            continue
        color = PALETTE[int(label) % len(PALETTE)]
        style = _outline_style(int(label) in abstained, color, abstain_face, abstain_edge)
        ax.scatter(xs[mask], ys[mask], s=point_size, alpha=0.9, **style)

    if highlight is not None:
        phi_level, phi_count, radius = highlight
        add_circle(ax, radius, color=abstain_edge, lw=2.0, alpha=0.95)
        if show_highlight_label:
            x0 = radius / np.sqrt(2.0)
            y0 = radius / np.sqrt(2.0)
            ax.annotate(
                rf"$\phi\approx{phi_level:.3f}$" + "\n" + f"Count={phi_count}",
                xy=(x0, y0),
                xytext=(x0 + 0.18, y0 + 0.10),
                textcoords="data",
                ha="left",
                va="bottom",
                fontsize=10,
                color=abstain_edge,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=abstain_edge, linewidth=1.0, shrinkA=4, shrinkB=4),
            )

    if show_abstention_note and cluster_table is not None and abstained:
        abstained_labels = sorted(abstained)
        ax.text(
            0.02,
            0.98,
            abstention_note_label(abstain_face) + " = abstained clusters: " + ", ".join(str(v) for v in abstained_labels),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.92),
        )

    if title is not None:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal", adjustable="box")
    set_unit_square_ticks(ax)


def draw_scatter_partition(ax, x1, x2, labels_full, k: int, xlabel: str, ylabel: str, title: str | None = None):
    colors = color_cycle(k)
    selection = select_indices(len(x1), max_points=9000)
    x_plot = np.asarray(x1)[selection]
    y_plot = np.asarray(x2)[selection]
    label_plot = np.asarray(labels_full)[selection]
    for label in range(k):
        mask = label_plot == label
        if np.any(mask):
            ax.scatter(x_plot[mask], y_plot[mask], s=10, color=colors[label], edgecolors="none", alpha=0.88)
    if title is not None:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _draw_sorted_segment(ax, xvals, yvals, color: str, is_abstained: bool, abstain_face: str, abstain_edge: str):
    if is_abstained:
        ax.plot(xvals, yvals, color=abstain_edge, linewidth=4.2, solid_capstyle="round", zorder=2)
        ax.plot(xvals, yvals, color=abstain_face, linewidth=2.5, solid_capstyle="round", zorder=3)
    else:
        ax.plot(xvals, yvals, color=color, linewidth=3.2, solid_capstyle="round", zorder=3)


def draw_sorted_panel(
    ax,
    unique_values,
    labels_unique,
    *,
    title: str | None = None,
    ylabel: str = r"$\phi(x_1,x_2)$",
    centers=None,
    cluster_table: pd.DataFrame | None = None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
    show_abstained_centers: bool = True,
):
    sorted_idx = np.arange(len(unique_values))
    label_order = np.sort(np.unique(labels_unique))
    table_lookup = cluster_table.set_index("label") if cluster_table is not None else None
    for label in label_order:
        mask = labels_unique == label
        if not np.any(mask):
            continue
        color = PALETTE[int(label) % len(PALETTE)]
        is_abstained = bool(table_lookup.loc[int(label), "is_abstained"]) if table_lookup is not None else False
        _draw_sorted_segment(
            ax,
            sorted_idx[mask],
            np.asarray(unique_values)[mask],
            color,
            is_abstained,
            abstain_face,
            abstain_edge,
        )
        if table_lookup is not None:
            center = float(table_lookup.loc[int(label), "center"])
        else:
            center = float(centers[int(label)])
        x0 = int(sorted_idx[mask][0])
        x1 = int(sorted_idx[mask][-1])
        if (not is_abstained) or show_abstained_centers:
            line_color = abstain_edge if is_abstained else color
            linewidth = 1.8 if is_abstained else 1.4
            ax.hlines(center, x0, x1, color=line_color, linestyle="--", linewidth=linewidth, alpha=0.85)

    if title is not None:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(r"Sorted-value index for $\phi$")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def draw_group_barplot(
    ax,
    cluster_table: pd.DataFrame,
    title: str,
    *,
    note_abstention: bool,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
    as_percentage: bool = False,
    y_max: float | None = None,
    percentage_tick_step: float = 0.05,
    xlabel: str = "Cluster index",
    numeric_xlabels: bool = False,
):
    xs = np.arange(1, len(cluster_table) + 1) if numeric_xlabels else np.arange(len(cluster_table))
    bars = []
    abstained_mask = cluster_table["is_abstained"].to_numpy(dtype=bool)
    shares = cluster_table["share"].to_numpy(dtype=float)
    for idx, row in enumerate(cluster_table.itertuples(index=False)):
        color = PALETTE[int(row.label) % len(PALETTE)]
        if bool(row.is_abstained):
            bar = ax.bar(xs[idx], row.share, color=abstain_face, edgecolor=abstain_edge, linewidth=1.7, width=0.72)[0]
        else:
            bar = ax.bar(xs[idx], row.share, color=color, edgecolor="none", width=0.72)[0]
        bars.append(bar)

    ymax = y_max if y_max is not None else max(float(shares.max()) * 1.18, 0.12)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel)
    if as_percentage:
        ax.set_ylabel("Percentage assigned")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        tick_step = max(float(percentage_tick_step), 0.01)
        ax.set_yticks(np.arange(0.0, ymax + tick_step * 0.5, tick_step))
    else:
        ax.set_ylabel("Share of all grid points")
    ax.set_xticks(xs)
    if numeric_xlabels:
        labels = [str(idx) for idx in xs]
    else:
        labels = [
            f"cluster {int(label)}" + (" (abstained)" if abst else "")
            for label, abst in zip(cluster_table["label"], abstained_mask)
        ]
    rotation = 0 if numeric_xlabels else 32
    alignment = "center" if numeric_xlabels else "right"
    ax.set_xticklabels(labels, rotation=rotation, ha=alignment)
    ax.grid(axis="y", alpha=0.25)
    for bar, share in zip(bars, shares):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            float(share) + ymax * 0.015,
            f"{float(share):.1%}" if as_percentage else f"{float(share):.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    if note_abstention and abstained_mask.any():
        abstained_labels = cluster_table.loc[cluster_table["is_abstained"], "label"].astype(int).tolist()
        ax.text(
            0.02,
            0.98,
            abstention_note_label(abstain_face) + " bars = abstained clusters: " + ", ".join(str(v) for v in abstained_labels),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.92),
        )


def draw_3d_partition(
    ax,
    x,
    y,
    phi_grid,
    label_grid,
    *,
    title: str | None = None,
    k: int | None = None,
    cluster_table: pd.DataFrame | None = None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    xs, ys, zs, gs = downsample_grid(x, y, phi_grid, label_grid, max_points=12000)
    if cluster_table is None:
        if k is None:
            k = int(np.max(label_grid)) + 1
        labels = list(range(k))
        abstained = set()
    else:
        labels = cluster_table["label"].astype(int).tolist()
        abstained = set(cluster_table.loc[cluster_table["is_abstained"], "label"].astype(int))

    for label in labels:
        mask = gs == label
        if not np.any(mask):
            continue
        color = PALETTE[int(label) % len(PALETTE)]
        if int(label) in abstained:
            ax.scatter(
                xs[mask],
                ys[mask],
                zs[mask],
                s=12,
                c=abstain_face,
                edgecolors=abstain_edge,
                linewidths=0.8,
                alpha=0.95,
                depthshade=False,
            )
        else:
            ax.scatter(
                xs[mask],
                ys[mask],
                zs[mask],
                s=10,
                c=color,
                edgecolors=color,
                linewidths=0.2,
                alpha=0.72,
                depthshade=False,
            )

    if title is not None:
        ax.set_title(title, pad=12)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(r"$\phi(x_1,x_2)$", rotation=90, labelpad=12)
    ax.view_init(elev=28, azim=-55)
    set_unit_square_ticks(ax)


def plot_3d_partition(
    x,
    y,
    phi_grid,
    label_grid,
    path: Path | str,
    *,
    title: str | None = None,
    k: int | None = None,
    cluster_table: pd.DataFrame | None = None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    fig = plt.figure(figsize=(9.8, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    draw_3d_partition(
        ax,
        x,
        y,
        phi_grid,
        label_grid,
        title=title,
        k=k,
        cluster_table=cluster_table,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    return save_figure(fig, path)


def plot_top_view(
    x,
    y,
    label_grid,
    path: Path | str,
    *,
    title: str | None = None,
    k: int | None = None,
    cluster_table: pd.DataFrame | None = None,
    highlight=None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
    show_abstention_note: bool = False,
    show_highlight_label: bool = False,
):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    draw_top_view(
        ax,
        x,
        y,
        label_grid,
        title=title,
        k=k,
        cluster_table=cluster_table,
        highlight=highlight,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
        show_abstention_note=show_abstention_note,
        show_highlight_label=show_highlight_label,
    )
    fig.tight_layout()
    return save_figure(fig, path)


def plot_scatter_partition(
    x1,
    x2,
    labels_full,
    path: Path | str,
    *,
    k: int,
    xlabel: str,
    ylabel: str,
    title: str | None = None,
):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    draw_scatter_partition(ax, x1, x2, labels_full, k, xlabel, ylabel, title=title)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_sorted(
    unique_values,
    labels_unique,
    path: Path | str,
    *,
    title: str | None = None,
    ylabel: str,
    centers=None,
    cluster_table: pd.DataFrame | None = None,
    abstain_face: str = ABSTAIN_FACE,
    abstain_edge: str = ABSTAIN_EDGE,
):
    fig, ax = plt.subplots(figsize=(10.0, 5.5))
    draw_sorted_panel(
        ax,
        unique_values,
        labels_unique,
        title=title,
        ylabel=ylabel,
        centers=centers,
        cluster_table=cluster_table,
        abstain_face=abstain_face,
        abstain_edge=abstain_edge,
    )
    fig.tight_layout()
    return save_figure(fig, path)


def plot_cluster_mass(
    labels_full,
    centers,
    path: Path | str,
    title: str = "Cluster shares",
    *,
    as_percentage: bool = False,
    y_max: float | None = None,
):
    k = len(centers)
    shares = cluster_shares(labels_full, k)
    colors = color_cycle(k)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    xpos = np.arange(1, k + 1)
    bars = ax.bar(xpos, shares, color=colors, width=0.72, edgecolor="none")
    ymax = y_max if y_max is not None else max(float(shares.max()) * 1.18, 0.12)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Cluster index")
    if as_percentage:
        ax.set_ylabel("Percentage assigned")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_yticks(np.linspace(0.0, ymax, 5))
    else:
        ax.set_ylabel("Share assigned")
    ax.set_title(title)
    ax.set_xticks(xpos)
    ax.grid(axis="y", alpha=0.25)
    for bar, share in zip(bars, shares):
        label = f"{share:.1%}" if as_percentage else f"{share:.3f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            share + ymax * 0.015,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    return save_figure(fig, path)


def _variance_axis_label(scale: float) -> str:
    if np.isclose(scale, 1.0):
        return "Within-cluster variance"
    power = int(round(np.log10(scale)))
    return rf"Within-cluster variance ($\times 10^{{{power}}}$)"


def plot_cluster_variance_bubble(
    cluster_table: pd.DataFrame,
    path: Path | str,
    *,
    title: str = "Within-cluster variance by cluster",
    scale: float = 1e4,
    min_marker_size: float = 110.0,
    max_marker_size: float = 1000.0,
):
    table = cluster_table.sort_values("center").reset_index(drop=True).copy()
    yvals = table["segment_mse"].to_numpy(dtype=float) * scale
    xvals = table["center"].to_numpy(dtype=float)
    shares = table["share"].to_numpy(dtype=float)
    share_min = float(shares.min())
    share_max = float(shares.max())
    if np.isclose(share_min, share_max):
        sizes = np.full_like(shares, 0.5 * (min_marker_size + max_marker_size))
    else:
        norm = (shares - share_min) / (share_max - share_min)
        sizes = min_marker_size + norm * (max_marker_size - min_marker_size)
    colors = [PALETTE[int(label) % len(PALETTE)] for label in table["label"]]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.scatter(xvals, yvals, s=sizes, c=colors, alpha=0.82, edgecolors="white", linewidths=0.8)

    x_pad = max(0.03, 0.05 * (xvals.max() - xvals.min()))
    y_pad = max(0.05 * float(yvals.max()), 0.04)
    for xval, yval, label in zip(xvals, yvals, table["label"]):
        ax.text(xval, yval + y_pad * 0.18, f"{int(label) + 1}", ha="center", va="bottom", fontsize=9)

    ax.set_xlim(float(xvals.min()) - x_pad, float(xvals.max()) + x_pad)
    ax.set_xlabel(r"Mean $\phi(x_1,x_2)$ in cluster")
    ax.set_ylabel(_variance_axis_label(scale))
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return save_figure(fig, path)


def write_cluster_mass_summary(path: Path | str, labels_full, centers, header: str):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shares = cluster_shares(labels_full, len(centers))
    order = np.argsort(-shares)
    largest = int(order[0])
    smallest = int(order[-1])
    with output_path.open("w") as handle:
        handle.write(header + "\n")
        handle.write("=" * 40 + "\n")
        for idx, share in enumerate(shares, start=1):
            handle.write(f"Cluster {idx}: share={share:.6f}, center={centers[idx - 1]:.6f}\n")
        handle.write("\n")
        handle.write(f"Largest-mass cluster: {largest + 1} (share={shares[largest]:.6f})\n")
        handle.write(f"Smallest-mass cluster: {smallest + 1} (share={shares[smallest]:.6f})\n")
        handle.write("\nRanking (highest to lowest share)\n")
        for rank, idx in enumerate(order, start=1):
            handle.write(f"{rank}. Cluster {idx + 1}: {shares[idx]:.6f}\n")
    return output_path


def plot_grid_with_circles(x, y, radii, path: Path | str):
    fig, ax = plt.subplots(figsize=(7.1, 7.1))
    xs, ys = downsample_grid(x, y, max_points=4500)
    ax.scatter(xs, ys, s=8, color="#8C97A1", alpha=0.40, edgecolors="none")
    for color, radius in zip(color_cycle(len(radii)), radii):
        add_circle(ax, radius, color=color, lw=1.6, alpha=0.95)
        ax.text(radius + 0.025, 0.015, rf"$\phi={np.exp(-radius**2):.3f}$", color=color, fontsize=9, ha="left", va="bottom")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal", adjustable="box")
    set_unit_square_ticks(ax)
    fig.tight_layout()
    return save_figure(fig, path)


def make_two_panel_figure(
    draw_left,
    draw_right,
    path: Path | str,
    *,
    left_panel_title: str,
    right_panel_title: str,
    left_width: float = 0.85,
    right_width: float = 1.15,
    left_title_fontsize: float = 11,
    right_title_fontsize: float = 11,
):
    fig = plt.figure(figsize=(14.0, 5.6))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[left_width, right_width],
        wspace=0.12,
        left=0.06,
        right=0.98,
        bottom=0.10,
        top=0.92,
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    draw_left(ax0)
    draw_right(ax1)
    ax0.set_title(left_panel_title, fontsize=left_title_fontsize)
    ax1.set_title(right_panel_title, fontsize=right_title_fontsize)
    return save_figure(fig, path)


def make_3d_top_view_figure(x, y, phi_grid, label_grid, path: Path | str, *, k: int):
    fig = plt.figure(figsize=(14.0, 6.5))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.3, 0.7],
        wspace=0.05,
        left=0.02,
        right=0.98,
        bottom=0.05,
        top=0.92,
    )
    ax0 = fig.add_subplot(gs[0, 0], projection="3d")
    ax1 = fig.add_subplot(gs[0, 1])
    draw_3d_partition(ax0, x, y, phi_grid, label_grid, k=k, title="(a) 3D view")
    draw_top_view(ax1, x, y, label_grid, k=k, title="(b) Archetype sets in X-space")
    return save_figure(fig, path)

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import pandas as pd

try:
    import numba as nb
    HAS_NUMBA = True
except ModuleNotFoundError:
    class _NumbaFallback:
        int64 = np.int64

        @staticmethod
        def njit(*args, **kwargs):
            def deco(func):
                return func

            return deco

    nb = _NumbaFallback()
    HAS_NUMBA = False


@dataclass
class PartitionResult:
    labels_unique: np.ndarray
    labels_sorted: np.ndarray
    labels_full: np.ndarray
    centers: np.ndarray
    objective_value: float
    weighted_sse: float
    cluster_table: pd.DataFrame | None = None
    abstained_labels: list[int] = field(default_factory=list)
    runtime_core: float | None = None
    runtime_e2e: float | None = None
    n_unique: int | None = None


def stable_unique_values(values: np.ndarray, round_digits: int = 12):
    order = np.argsort(values, kind="mergesort")
    sorted_values = np.asarray(values, dtype=float)[order]
    rounded = np.round(sorted_values, round_digits)
    _, first_idx, counts = np.unique(rounded, return_index=True, return_counts=True)
    unique_values = sorted_values[first_idx]
    return order, sorted_values, unique_values, counts.astype(int)


def compress_to_unique_phi(values: np.ndarray, sorted_labels: np.ndarray, round_digits: int = 12):
    sorted_values = np.sort(np.asarray(values), kind="mergesort")
    labels = np.asarray(sorted_labels)
    if sorted_values.shape[0] != labels.shape[0]:
        raise ValueError("sorted_labels must align with the stable sort of values")
    _, first_idx, counts = np.unique(
        np.round(sorted_values, round_digits),
        return_index=True,
        return_counts=True,
    )
    unique_values = sorted_values[first_idx]
    labels_unique = np.empty(len(first_idx), dtype=int)
    k = int(labels.max()) + 1 if labels.size else 0
    for idx, (start, count) in enumerate(zip(first_idx, counts)):
        block = labels[start : start + count]
        freq = np.bincount(block, minlength=k)
        labels_unique[idx] = int(np.flatnonzero(freq == freq.max())[0])
    return unique_values, counts.astype(int), labels_unique


def cluster_shares(labels_full: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(labels_full, minlength=k).astype(float) / len(labels_full)


def choose_highlight_phi(values: np.ndarray, round_digits: int = 12):
    sorted_values = np.sort(np.asarray(values), kind="mergesort")
    _, first_idx, counts = np.unique(
        np.round(sorted_values, round_digits),
        return_index=True,
        return_counts=True,
    )
    unique_values = sorted_values[first_idx]
    counts = counts.astype(int)
    mask = (unique_values > 0.35) & (unique_values < 0.80) & (counts > 1)
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        candidates = np.flatnonzero(counts > 1)
    target = 0.60
    idx = candidates[np.argmin(np.abs(unique_values[candidates] - target) - 1e-12 * counts[candidates])]
    phi_level = float(unique_values[idx])
    phi_count = int(counts[idx])
    radius = float(np.sqrt(max(0.0, -np.log(phi_level))))
    return phi_level, phi_count, radius


def _weighted_segment_cost(prefix_w, prefix_x, prefix_x2, i: int, j: int) -> float:
    weight = prefix_w[j + 1] - prefix_w[i]
    value_sum = prefix_x[j + 1] - prefix_x[i]
    value_sq_sum = prefix_x2[j + 1] - prefix_x2[i]
    if weight <= 0:
        return 0.0
    return float(value_sq_sum - (value_sum * value_sum) / weight)


def _solve_weighted_standard_core(unique_values: np.ndarray, weights: np.ndarray, k: int):
    n = len(unique_values)
    if k < 1 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")

    prefix_w = np.concatenate([[0.0], np.cumsum(weights)])
    prefix_x = np.concatenate([[0.0], np.cumsum(weights * unique_values)])
    prefix_x2 = np.concatenate([[0.0], np.cumsum(weights * unique_values * unique_values)])

    def cost(i: int, j: int) -> float:
        return _weighted_segment_cost(prefix_w, prefix_x, prefix_x2, i, j)

    prev = np.full(n, np.inf)
    cur = np.full(n, np.inf)
    arg = np.full((k + 1, n), -1, dtype=int)

    for j in range(n):
        prev[j] = cost(0, j)
        arg[1, j] = 0

    def dc_row(kk: int, left: int, right: int, opt_left: int, opt_right: int) -> None:
        if left > right:
            return
        mid = (left + right) // 2
        best_value = np.inf
        best_idx = -1
        start = max(opt_left, kk - 1)
        end = min(opt_right, mid)
        for i in range(start, end + 1):
            prev_cost = 0.0 if i == 0 else prev[i - 1]
            value = prev_cost + cost(i, mid)
            if value < best_value:
                best_value = value
                best_idx = i
        cur[mid] = best_value
        arg[kk, mid] = best_idx
        dc_row(kk, left, mid - 1, opt_left, best_idx)
        dc_row(kk, mid + 1, right, best_idx, opt_right)

    for kk in range(2, k + 1):
        cur.fill(np.inf)
        dc_row(kk, 0, n - 1, 0, n - 1)
        prev, cur = cur, prev

    labels_unique = np.zeros(n, dtype=int)
    centers = np.zeros(k, dtype=float)
    j = n - 1
    for kk in range(k, 0, -1):
        i = arg[kk, j]
        if i < 0:
            raise RuntimeError("Weighted DP backtrack failed")
        labels_unique[i : j + 1] = kk - 1
        weight = prefix_w[j + 1] - prefix_w[i]
        value_sum = prefix_x[j + 1] - prefix_x[i]
        centers[kk - 1] = value_sum / weight
        j = i - 1

    return float(prev[-1]), labels_unique, centers


@nb.njit(cache=True)
def _dp_theorem5_core(phi, p, k, sigma2):
    n = len(phi)
    pp = np.zeros(n + 1)
    pphi = np.zeros(n + 1)
    pphi2 = np.zeros(n + 1)
    for i in range(n):
        pp[i + 1] = pp[i] + p[i]
        pphi[i + 1] = pphi[i] + p[i] * phi[i]
        pphi2[i + 1] = pphi2[i] + p[i] * phi[i] * phi[i]

    inf = 1e30
    d = np.full((k + 1, n + 1), inf)
    b = np.zeros((k + 1, n + 1), dtype=nb.int64)
    d[0, 0] = 0.0

    for kk in range(1, k + 1):
        for nn in range(kk, n + 1):
            best = inf
            best_a = kk
            for a in range(kk, nn + 1):
                w = pp[nn] - pp[a - 1]
                s = pphi[nn] - pphi[a - 1]
                s2 = pphi2[nn] - pphi2[a - 1]
                seg_sse = s2 - s * s / w if w > 0 else 0.0
                seg_cost = seg_sse - sigma2 * w
                if seg_cost > 0.0:
                    seg_cost = 0.0
                value = d[kk - 1, a - 1] + seg_cost
                if value < best:
                    best = value
                    best_a = a
            d[kk, nn] = best
            b[kk, nn] = best_a

    labels = np.empty(n, dtype=nb.int64)
    centers = np.empty(k)
    nn = n
    for kk in range(k, 0, -1):
        a = b[kk, nn]
        w = pp[nn] - pp[a - 1]
        s = pphi[nn] - pphi[a - 1]
        centers[kk - 1] = s / w if w > 0 else phi[a - 1]
        for i in range(a - 1, nn):
            labels[i] = kk - 1
        nn = a - 1

    return d[k, n], labels, centers


def _build_cluster_table(
    unique_values: np.ndarray,
    counts: np.ndarray,
    labels_unique: np.ndarray,
    centers: np.ndarray,
    sigma2: float | None = None,
) -> pd.DataFrame:
    total_n = int(counts.sum())
    rows = []
    for label in range(len(centers)):
        mask = labels_unique == label
        block_values = unique_values[mask]
        block_counts = counts[mask]
        probs = block_counts / total_n
        center = float(centers[label])
        seg_sse = float(np.sum(probs * (block_values - center) ** 2))
        weight = float(probs.sum())
        seg_mse = seg_sse / weight if weight > 0 else 0.0
        rows.append(
            {
                "label": int(label),
                "center": center,
                "count": int(block_counts.sum()),
                "share": float(block_counts.sum() / total_n),
                "weight": weight,
                "segment_sse": seg_sse,
                "segment_mse": seg_mse,
                "start_phi": float(block_values[0]),
                "end_phi": float(block_values[-1]),
                "objective_contribution": (
                    float(min(seg_sse - sigma2 * weight, 0.0)) if sigma2 is not None else seg_sse
                ),
                "is_abstained": (
                    bool(seg_sse > sigma2 * weight + 1e-12) if sigma2 is not None else False
                ),
            }
        )
    return pd.DataFrame(rows)


def build_cluster_table(
    unique_values: np.ndarray,
    counts: np.ndarray,
    labels_unique: np.ndarray,
    centers: np.ndarray,
    sigma2: float | None = None,
) -> pd.DataFrame:
    return _build_cluster_table(unique_values, counts, labels_unique, centers, sigma2=sigma2)


def solve_standard_partition(
    unique_values: np.ndarray,
    counts: np.ndarray,
    order: np.ndarray,
    k: int,
) -> PartitionResult:
    total_start = perf_counter()
    probs = counts.astype(float) / counts.sum()
    core_start = perf_counter()
    objective_value, labels_unique, centers = _solve_weighted_standard_core(unique_values, probs, k)
    runtime_core = perf_counter() - core_start
    labels_sorted = np.repeat(labels_unique, counts)
    labels_full = np.empty(len(order), dtype=int)
    labels_full[order] = labels_sorted
    cluster_table = _build_cluster_table(unique_values, counts, labels_unique, centers, sigma2=None)
    return PartitionResult(
        labels_unique=labels_unique,
        labels_sorted=labels_sorted,
        labels_full=labels_full,
        centers=centers,
        objective_value=float(objective_value),
        weighted_sse=float(cluster_table["segment_sse"].sum()),
        cluster_table=cluster_table,
        abstained_labels=[],
        runtime_core=runtime_core,
        runtime_e2e=perf_counter() - total_start,
        n_unique=len(unique_values),
    )


def solve_theorem5_partition(
    unique_values: np.ndarray,
    counts: np.ndarray,
    order: np.ndarray,
    k: int,
    sigma2: float,
) -> PartitionResult:
    total_start = perf_counter()
    probs = counts.astype(float) / counts.sum()
    core_start = perf_counter()
    objective_value, labels_unique, centers = _dp_theorem5_core(unique_values, probs, k, float(sigma2))
    runtime_core = perf_counter() - core_start
    labels_sorted = np.repeat(labels_unique, counts)
    labels_full = np.empty(len(order), dtype=int)
    labels_full[order] = labels_sorted
    cluster_table = _build_cluster_table(unique_values, counts, labels_unique, centers, sigma2=float(sigma2))
    abstained_labels = cluster_table.loc[cluster_table["is_abstained"], "label"].astype(int).tolist()
    return PartitionResult(
        labels_unique=labels_unique,
        labels_sorted=labels_sorted,
        labels_full=labels_full,
        centers=centers,
        objective_value=float(objective_value),
        weighted_sse=float(cluster_table["segment_sse"].sum()),
        cluster_table=cluster_table,
        abstained_labels=abstained_labels,
        runtime_core=runtime_core,
        runtime_e2e=perf_counter() - total_start,
        n_unique=len(unique_values),
    )


def dp_partition(values: np.ndarray, k: int, round_digits: int = 12) -> PartitionResult:
    total_start = perf_counter()
    order, _, unique_values, counts = stable_unique_values(values, round_digits=round_digits)
    result = solve_standard_partition(unique_values, counts, order, k)
    result.runtime_e2e = perf_counter() - total_start
    result.n_unique = len(unique_values)
    return result


def select_sigma2_for_exact_abstention(
    unique_values: np.ndarray,
    counts: np.ndarray,
    order: np.ndarray,
    k: int,
    target_abstained: int,
    sigma2_max: float,
):
    cache: dict[float, PartitionResult] = {}

    def solve(sigma2: float) -> PartitionResult:
        key = round(float(sigma2), 12)
        if key not in cache:
            cache[key] = solve_theorem5_partition(unique_values, counts, order, k, float(sigma2))
        return cache[key]

    upper_scan = min(sigma2_max, 1e-2) if target_abstained > 0 else sigma2_max
    sigma_candidates = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.logspace(-10, np.log10(max(upper_scan, 1e-10)), 25),
            ]
        )
    )
    matches = []
    for value in sigma_candidates:
        result = solve(float(value))
        if len(result.abstained_labels) == target_abstained:
            matches.append((float(value), result))

    if not matches:
        raise RuntimeError("Could not find a sigma^2 that yields the requested number of abstained clusters.")

    sigma2, result = matches[len(matches) // 2]
    return sigma2, result, matches[0][0], matches[-1][0]

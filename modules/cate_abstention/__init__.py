from .core import (
    HAS_NUMBA,
    PartitionResult,
    build_cluster_table,
    choose_highlight_phi,
    cluster_shares,
    compress_to_unique_phi,
    dp_partition,
    select_sigma2_for_exact_abstention,
    solve_standard_partition,
    solve_theorem5_partition,
    stable_unique_values,
)
from .example1 import run_acic_example, run_example1_simulation
from .reports import run_sigma_cluster_path_report, run_sigma_transition_report
from .sanity import run_sanity_check
from .section51_cluster_level import (
    DEFAULT_REPRESENTATIVE_SIGMA2,
    DEFAULT_SIGMA_GRID,
    load_or_compute_section51_sigma_grid,
    run_section51_cluster_level,
)
from .theorem5 import (
    build_unit_level_table,
    make_standard_vs_theorem5_comparison,
    make_theorem5_reference_figure,
    run_theorem5_simulation,
)

__all__ = [
    "PartitionResult",
    "HAS_NUMBA",
    "build_unit_level_table",
    "build_cluster_table",
    "choose_highlight_phi",
    "cluster_shares",
    "compress_to_unique_phi",
    "dp_partition",
    "make_standard_vs_theorem5_comparison",
    "make_theorem5_reference_figure",
    "DEFAULT_REPRESENTATIVE_SIGMA2",
    "DEFAULT_SIGMA_GRID",
    "run_acic_example",
    "run_example1_simulation",
    "run_sanity_check",
    "load_or_compute_section51_sigma_grid",
    "run_section51_cluster_level",
    "run_sigma_cluster_path_report",
    "run_sigma_transition_report",
    "run_theorem5_simulation",
    "select_sigma2_for_exact_abstention",
    "solve_standard_partition",
    "solve_theorem5_partition",
    "stable_unique_values",
]

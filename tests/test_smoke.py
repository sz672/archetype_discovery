from pathlib import Path

from cate_abstention.example1 import run_example1_simulation
from cate_abstention.section51_cluster_level import run_section51_cluster_level


def test_sanity_check_runs(tmp_path: Path):
    run_example1_simulation(tmp_path / "Figures" / "example1", grid_size=80)
    run_section51_cluster_level(
        tmp_path / "Figures" / "section51_cluster_level",
        grid_size=35,
        sigma_values=[2e-4, 8e-4, 1e-3],
        representative_sigma2=1e-3,
    )
    assert (tmp_path / "Figures" / "example1" / "simulation_top_view_sorted.png").exists()
    assert (tmp_path / "Figures" / "section51_cluster_level" / "outputs" / "section51_reference.png").exists()

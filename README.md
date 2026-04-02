# `cate-abstention`

This repository is organized so reusable code lives in `modules/` and plotting entrypoints live in `plots/`.

## Layout

```text
simulation+abstention/
  modules/
    cate_abstention/
      __init__.py
      core.py
      plotting.py
      example1.py
      theorem5.py
      reports.py
      sanity.py
      section51_cluster_level.py
  plots/
    example1.py
    section51_cluster_level.py
    sanity_check.py
  tests/
    test_smoke.py
  Figures/
  pyproject.toml
  README.md
```

## Design

- `modules/cate_abstention/core.py`: dynamic-programming partition solvers and abstention logic.
- `modules/cate_abstention/plotting.py`: reusable plotting utilities.
- `modules/cate_abstention/example1.py`: reusable Example 1 simulation and ACIC figure builders.
- `modules/cate_abstention/theorem5.py`: reusable Theorem 5 figure builders.
- `modules/cate_abstention/reports.py`: reusable sigma-transition and sigma-cluster-path report builders.
- `modules/cate_abstention/section51_cluster_level.py`: unified Section 5.1 cluster-level abstention cache and figure builder.
- `plots/*.py`: thin scripts that call the reusable functions and write figures.

## Install

Editable install:

```bash
pip install -e .
```

If you do not install the package, local runs can still use:

```bash
PYTHONPATH=modules python plots/example1.py
```

## Example scripts

```bash
PYTHONPATH=modules python plots/example1.py
PYTHONPATH=modules python plots/section51_cluster_level.py
PYTHONPATH=modules python plots/sanity_check.py
```

Outputs are written to `Figures/` by default.

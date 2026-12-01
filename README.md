# STATS600_Project

## General Plan 

- Data Cleaning: 
- Initial Model fits: 
- Feature Engineering: 

## Environment Setup

The R environment is managed with renv. Package versions are pinned in `renv.lock`, and the packages the project needs are listed in
`DESCRIPTION`.

One-time setup (run from the project root):

```sh
Rscript setup.R
```

This installs the pinned packages into the project library (`renv/library`, which git
ignores) and registers the **R (STATS600 renv)** Jupyter kernel. Select that kernel
when you open the notebooks in `EDA/`, `FinalModel/`, or `ModelFittingScratchWork/`.

Use the R version recorded in `renv.lock` (4.6.x) if you can. With an older R, CRAN has no
prebuilt binaries for some pinned packages, so they compile from source. On macOS, data.table
can then fail with `symbol not found ... ___kmpc_dispatch_deinit` (an OpenMP mismatch between
Xcode's compiler and R's bundled libomp). `setup.R` detects this and rebuilds data.table without
OpenMP, so you can just rerun it.

To add a package:

1. Add it to the `Imports:` list in `DESCRIPTION`.
2. Run `renv::install("pkg")` and then `renv::snapshot()` from an R session in the project root.
3. Commit the updated `DESCRIPTION` and `renv.lock`.

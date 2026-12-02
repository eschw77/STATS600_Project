# Stage 2 of Source15Test.ipynb on the cluster, after every airport's stage-1 task has finished: choose the pooled lambda
# from all held-out forecasts, then write
#   <out_dir>/lambda_choice.csv
#   <out_dir>/weights/<AP>.csv   non-zero final weights at the chosen grid position
#   <out_dir>/fit_summary.csv
# with out_dir = outputs/source15_test_98_imputed (source15_pipeline.R).
#
# Usage, from the repository root:
#   RENV_PROJECT=$PWD Rscript --no-init-file Source15Test/collect_source15.R

project <- normalizePath(Sys.getenv("RENV_PROJECT", getwd()))
Sys.setenv(RENV_PROJECT = project)
source(file.path(project, "renv", "activate.R"))
setwd(file.path(project, "Source15Test"))
source("source15_pipeline.R")

cat("Network sources =", network_sources, "| collecting", normalizePath(out_dir, mustWork = FALSE), "\n")
choice <- collect_outputs()
cat("Chose lambda for", nrow(distinct(choice, model, target, h)), "estimator x target x lead series\n")

# Sizes of what will be committed: GitHub rejects files over 100 MB and warns above 50 MB
files <- c(list.files(out_path("loyo"), full.names = TRUE), list.files(out_path("weights"), full.names = TRUE),
           file.path(out_dir, c("lambda_choice.csv", "fit_summary.csv")))
mb <- file.size(files) / 1e6
cat(sprintf("Committed outputs: %d files, %.1f MB in all, largest %.2f MB (%s)\n",
            length(files), sum(mb), max(mb), basename(files[which.max(mb)])))
if (any(mb > 50)) warning("files over 50 MB: ", paste(basename(files[mb > 50]), collapse = " "))

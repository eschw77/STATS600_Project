# Stage 2 of LassoFullNetworkModel.ipynb on the cluster, after every airport's stage-1 task has finished: choose the
# pooled lambda from all held-out forecasts, then write
#   outputs/lasso_full_network/lambda_choice.csv
#   outputs/lasso_full_network/weights/<AP>.csv   non-zero final weights at the chosen grid position
#   outputs/lasso_full_network/fit_summary.csv
#
# Usage, from the repository root:
#   RENV_PROJECT=$PWD Rscript --no-init-file Notebooks/EVAN/collect_full_network.R

project <- normalizePath(Sys.getenv("RENV_PROJECT", getwd()))
Sys.setenv(RENV_PROJECT = project)
source(file.path(project, "renv", "activate.R"))
setwd(file.path(project, "Notebooks", "EVAN"))
source("full_network_pipeline.R")

choice <- collect_outputs()
cat("Chose lambda for", nrow(distinct(choice, model, target, h)), "estimator x target x lead series\n")

# Sizes of what will be committed: GitHub rejects files over 100 MB and warns above 50 MB
files <- c(list.files(out_path("loyo"), full.names = TRUE), list.files(out_path("weights"), full.names = TRUE),
           file.path(out_dir, c("lambda_choice.csv", "fit_summary.csv")))
mb <- file.size(files) / 1e6
cat(sprintf("Committed outputs: %d files, %.1f MB in all, largest %.2f MB (%s)\n",
            length(files), sum(mb), max(mb), basename(files[which.max(mb)])))
if (any(mb > 50)) warning("files over 50 MB: ", paste(basename(files[mb > 50]), collapse = " "))

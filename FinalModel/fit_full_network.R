# Stage 1 of LassoFullNetworkModel.ipynb on the cluster: fit the LASSOs for ONE airport and write
#   <out_dir>/loyo/<AP>.csv    held-out forecasts at every grid position (committed)
#   <out_dir>/paths/<AP>.rds   final models' coefficient paths (cluster only, gitignored)
# FULLNET_SOURCES picks the variant (see full_network_pipeline.R):
#   unset or "target"  15 target airports as sources, out_dir outputs/lasso_full_network     (slurm/*_full_network.*)
#   "all"              all 98 airports as sources,    out_dir outputs/lasso_full_network_98  (slurm/*_full_network_98.*)
# FULLNET_IMPUTE=1 imputes missing own-window values (rules in full_network_pipeline.R) and appends "_imputed" to out_dir.
#
# Usage, from the repository root:
#   [FULLNET_SOURCES=all] [FULLNET_IMPUTE=1] RENV_PROJECT=$PWD Rscript --no-init-file FinalModel/fit_full_network.R <array index | airport code> [--force]
# An airport whose outputs already exist is skipped unless --force is given.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: fit_full_network.R <array index | airport code> [--force]")
project <- normalizePath(Sys.getenv("RENV_PROJECT", getwd()))
Sys.setenv(RENV_PROJECT = project)
source(file.path(project, "renv", "activate.R"))
setwd(file.path(project, "FinalModel"))
source("full_network_pipeline.R")

key <- args[1]
ap  <- if (grepl("^[0-9]+$", key)) all_airports[as.integer(key)] else key
if (is.na(ap) || !ap %in% all_airports) stop("no airport for '", key, "' (", length(all_airports), " airports)")
if (airport_done(ap) && !"--force" %in% args) {
  cat(ap, ": outputs exist, skipping (use --force to refit)\n")
  quit(save = "no")
}

t0 <- Sys.time()
cat(ap, ": network sources =", network_sources, "(", length(source_airports), "airports ), impute own window =", impute_own,
    ", estimators",
    paste(names(estimators), collapse = " "), ", writing to", normalizePath(out_dir, mustWork = FALSE), "\n")
cat(ap, ": building the network block on", n_cores, "cores\n")
net <- build_network()
cat(ap, ": network block built in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min; fitting\n")
res <- fit_airport(ap, net)
write_airport(ap, res)
cat(ap, ":", nrow(res$summary), "fits,", nrow(res$loyo), "held-out forecasts,",
    round(file.size(out_path("loyo", ap)) / 1e6, 2), "MB CSV, total",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

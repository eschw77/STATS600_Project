# Stage 1 of LassoFullNetworkModel.ipynb on the cluster: fit the three LASSOs for ONE airport and write
#   outputs/lasso_full_network/loyo/<AP>.csv    held-out forecasts at every grid position (committed)
#   outputs/lasso_full_network/paths/<AP>.rds   final models' coefficient paths (cluster only, gitignored)
#
# Usage, from the repository root:
#   RENV_PROJECT=$PWD Rscript --no-init-file Notebooks/EVAN/fit_full_network.R <array index | airport code> [--force]
# An airport whose outputs already exist is skipped unless --force is given.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: fit_full_network.R <array index | airport code> [--force]")
project <- normalizePath(Sys.getenv("RENV_PROJECT", getwd()))
Sys.setenv(RENV_PROJECT = project)
source(file.path(project, "renv", "activate.R"))
setwd(file.path(project, "Notebooks", "EVAN"))
source("full_network_pipeline.R")

key <- args[1]
ap  <- if (grepl("^[0-9]+$", key)) all_airports[as.integer(key)] else key
if (is.na(ap) || !ap %in% all_airports) stop("no airport for '", key, "' (", length(all_airports), " airports)")
if (airport_done(ap) && !"--force" %in% args) {
  cat(ap, ": outputs exist, skipping (use --force to refit)\n")
  quit(save = "no")
}

t0 <- Sys.time()
cat(ap, ": building the network block on", n_cores, "cores\n")
net <- build_network()
cat(ap, ": network block built in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min; fitting\n")
res <- fit_airport(ap, net)
write_airport(ap, res)
cat(ap, ":", nrow(res$summary), "fits,", nrow(res$loyo), "held-out forecasts,",
    round(file.size(out_path("loyo", ap)) / 1e6, 2), "MB CSV, total",
    round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")

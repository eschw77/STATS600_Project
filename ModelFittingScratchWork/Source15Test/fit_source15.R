# Stage 1 of Source15Test.ipynb on the cluster: fit the net15 LASSOs for ONE airport and write
#   <out_dir>/loyo/<AP>.csv    held-out forecasts at every grid position (committed)
#   <out_dir>/paths/<AP>.rds   final models' coefficient paths (cluster only, gitignored)
# with out_dir = outputs/source15_test_98_imputed (source15_pipeline.R).
#
# Usage, from the repository root:
#   RENV_PROJECT=$PWD Rscript --no-init-file Source15Test/fit_source15.R <array index | airport code> [--force]
# An airport whose outputs already exist is skipped unless --force is given.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("usage: fit_source15.R <array index | airport code> [--force]")
project <- normalizePath(Sys.getenv("RENV_PROJECT", getwd()))
Sys.setenv(RENV_PROJECT = project)
source(file.path(project, "renv", "activate.R"))
setwd(file.path(project, "Source15Test"))
source("source15_pipeline.R")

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

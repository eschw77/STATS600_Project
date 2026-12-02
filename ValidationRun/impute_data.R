# Step 2 of the validation run: impute the missing values left by prepare_data.R, so every origin can be forecast.
#
# Usage, from the repository root, after prepare_data.R:
#   Rscript ValidationRun/impute_data.R [dir]                            (dir defaults to ValidationRun/prepared)
#
# The rules are the final model's (FULLNET_IMPUTE=1 in FinalModel/full_network_pipeline.R; slide "Missing data: every
# forecast gets made"). On departures from climatology, for each variable of the airport's OWN 15-day window, in order:
#   1. gaps of up to 3 days: carry the last value forward; at the start of the window, fill backward from the first
#      observed day
#   2. a 5/10/15-day mean averages the days that are observed
#   3. a lag (day 15, 14 or 13) still missing, or a mean with no observed day, takes the mean of the window's observed days
#   4. a variable missing for the whole window is set to 0, its climatology
# NETWORK features: gaps of up to 3 days are carried forward (never backward); anything still missing is set to 0.
#
# Reads inputs.rds and normals.rds. Writes, in the same directory:
#   features_imputed.rds       same layout as features.rds, with no missing values: the model's inputs
#   imputation_own.csv         one row per airport x origin: the last rule its own window needed, how many of the 126
#                              features rule 1's backward fill, rules 2-3 and rule 4 filled, and the variables set to 0
#   imputation_network.csv     one row per origin x source airport with a network value set to 0

source("ValidationRun/prepare_data.R")

needs <- c("complete", "rule 1 (start of window)", "rules 2-3", "rule 4")   # "complete": carry-forward at most

impute_features <- function(inputs, normals) {
  vars <- colnames(normals[[1]])
  key  <- c("airport", "origin")
  values <- \(f) as.matrix(select(f, -any_of(key)))
  # carry-forward only, then rule 1, then rules 1-3; rule 4 is what is still missing after that
  f0 <- build_features(inputs, normals, vars)
  f1 <- build_features(inputs, normals, vars, leading = TRUE)$own
  f3 <- build_features(inputs, normals, vars, leading = TRUE, fill_mean = TRUE)$own
  stopifnot(identical(f0$own[key], f3[key]), identical(f1[key], f3[key]), identical(names(f0$own), names(f3)))

  n0 <- is.na(values(f0$own)); n1 <- is.na(values(f1)); n3 <- is.na(values(f3))
  var_of <- str_remove(colnames(n3), "_(l\\d|avg\\d+)$")
  own_log <- f3[key] |>
    mutate(need = factor(case_when(rowSums(n3) > 0 ~ needs[4], rowSums(n1) > 0 ~ needs[3], rowSums(n0) > 0 ~ needs[2],
                                   TRUE ~ needs[1]), needs),
           n_rule1 = rowSums(n0 & !n1), n_rules23 = rowSums(n1 & !n3), n_rule4 = rowSums(n3),
           zeroed = apply(n3, 1, \(r) paste(unique(var_of[r]), collapse = " ")))

  net_log <- f0$network |>
    pivot_longer(-origin, names_to = c("source", "feature"), names_pattern = "^net_([A-Z]+)_(.*)$") |>
    filter(is.na(value)) |>
    summarise(n_zeroed = n(), features = paste(feature, collapse = " "), .by = c(origin, source))

  zero <- \(f) mutate(f, across(-any_of(key), \(x) replace_na(x, 0)))
  features <- list(own = zero(f3), network = zero(f0$network))
  stopifnot(all(is.finite(values(features$own))), all(is.finite(values(features$network))))
  list(features = features, own_log = own_log, net_log = net_log)
}

impute_main <- function(args) {
  dir <- if (length(args) >= 1) args[1] else "ValidationRun/prepared"
  if (!all(file.exists(file.path(dir, c("inputs.rds", "normals.rds"))))) stop("run prepare_data.R first: no inputs in ", dir)
  r <- impute_features(readRDS(file.path(dir, "inputs.rds")), readRDS(file.path(dir, "normals.rds")))
  saveRDS(r$features, file.path(dir, "features_imputed.rds"))
  write_csv(r$own_log, file.path(dir, "imputation_own.csv"))
  write_csv(r$net_log, file.path(dir, "imputation_network.csv"))

  e <- new.env()
  load("data/weather_clean_collin_none.rda", envir = e)
  cat("Own windows by the last rule they needed:\n")
  bind_rows(mutate(r$own_log, airports = "all"),
            filter(r$own_log, airport %in% e$target_airports) |> mutate(airports = "targets")) |>
    count(airports, need) |>
    mutate(pct = round(100 * n / sum(n), 2), .by = airports) |>
    print(n = Inf)
  n_net <- nrow(r$features$network) * (ncol(r$features$network) - 1)
  cat("Network values set to 0:", sum(r$net_log$n_zeroed), "of", n_net,
      sprintf("(%.2f%%)\n", 100 * sum(r$net_log$n_zeroed) / n_net))
  cat("Wrote", file.path(dir, "features_imputed.rds"), "\n")
}

if (sys.nframe() == 0) impute_main(commandArgs(trailingOnly = TRUE))

# Source 15 test: FinalModel/full_network_pipeline.R with a larger per-source network block, imputed own window.
#
# A copy of the FinalModel pipeline (98 sources, FULLNET_IMPUTE=1). Changes only:
#   * network block, 15 features per source: the 5 of net5 (tmean l0, l1, avg5; slp_mean l0, l1), the tmean terms
#     repeated for tmin and tmax (l0, l1, avg5 each), and hum_mean and wind_mean (l0, l1 each).
#   * one estimator, net15. The comparison models (net5, full) are read from the committed imputed run,
#     ../outputs/lasso_full_network_98_imputed, and are not refitted.
#   * the network block is built for the 6 variables it needs, not all 21 (same values, far less memory).
#   * 98 sources and the imputation rules are fixed, so FULLNET_SOURCES and FULLNET_IMPUTE are not read.
#   * out_dir is ../outputs/source15_test_98_imputed. Nothing under ../outputs/lasso_full_network* is written.
# The own window, folds, climatologies, 16-point path, pooled lambda and imputation rules 1-4 are unchanged (the rules
# are described at the top of FinalModel/full_network_pipeline.R).
#
# Sourced, with the working directory set to Source15Test, by Source15Test.ipynb and by fit_source15.R / collect_source15.R.
#
# Outputs, under out_dir:
#   loyo/<AP>.csv        held-out 15th-of-month forecasts of every fold at all n_lambda grid positions (p01..p16)
#   paths/<AP>.rds       final models' full coefficient paths and the per-fit summary (cluster only, gitignored)
#   lambda_choice.csv    pooled grid position per target x lead x held-out year (i_loyo) and final (i_final)
#   weights/<AP>.csv     final models' non-zero weights at i_final, with each column's training sd
#   fit_summary.csv      one row per fit: training/test rows and design width

suppressPackageStartupMessages({
  library(tidyverse)
  library(glmnet)
})

# ---- Settings ---------------------------------------------------------------------------------------------------
datasets         <- c("means", "none")           # both loaded: a row is kept only when complete in both (as before)
fit_ds           <- "none"                       # the data set every model here is fitted on
targets          <- c("tmax", "tmean", "tmin")
horizons         <- 1:5                          # forecast day = 15 + h
window_days      <- 15                           # a forecast may use the 15 days ending at the origin
n_harmonics      <- 2                            # annual sine/cosine pairs in the climatology
max_fill         <- 3                            # longest gap (days) filled inside a window
drop_vars        <- c("gust_max", "wind_dir")
n_lambda         <- 16                           # glmnet's own path ...
lambda_min_ratio <- 1e-3                         # ... from lambda_max down to 1e-3 lambda_max
min_train_rows   <- 1000                         # skip a fit with fewer complete training origins than this
net5_keep        <- c("tmean_l0", "tmean_l1", "tmean_avg5", "slp_mean_l0", "slp_mean_l1")   # the final model's block
net15_keep       <- c(net5_keep, "tmin_l0", "tmin_l1", "tmin_avg5", "tmax_l0", "tmax_l1", "tmax_avg5",
                      "hum_mean_l0", "hum_mean_l1", "wind_mean_l0", "wind_mean_l1")                  # this test's block
stopifnot(length(net15_keep) == 15, !anyDuplicated(net15_keep))
network_sources  <- "all"                        # 98 sources, as in the final model
impute_own       <- TRUE                         # the imputed own window, as in the final model
estimators       <- c(net15 = "LASSO + 98-airport network, 15 per source")
n_cores          <- local({
  slurm <- suppressWarnings(as.integer(Sys.getenv("SLURM_CPUS_PER_TASK")))
  if (!is.na(slurm)) slurm
  else if (.Platform$OS.type == "windows") 1
  else max(1, min(8, parallel::detectCores() - 1))
})
out_dir          <- "../outputs/source15_test_98_imputed"
dir_final        <- "../outputs/lasso_full_network_98_imputed"   # the committed imputed run: read only
csv_ext          <- ".csv"                       # ".csv.gz" writes gzip-compressed CSVs (~1/3 the size); readr reads both
pred_digits      <- 3                            # stored forecasts are rounded to 0.001 °F

ratio_grid  <- lambda_min_ratio^seq(0, 1, length.out = n_lambda)   # lambda / lambda_max at each grid position
lambda_cols <- sprintf("p%02d", seq_len(n_lambda))                 # forecast columns of loyo/<AP>.csv

# fill_window, harmonics, season_basis, window_features, fit_normals, normal_at, departures, span_ok, pad,
# path_predict: an unchanged copy of FinalModel/lasso_departure_helpers.R. They read the settings above.
source("lasso_departure_helpers.R")

out_path <- function(kind, ap = NULL, root = out_dir) {
  dir <- file.path(root, kind)
  if (is.null(ap)) dir else file.path(dir, paste0(ap, if (kind == "paths") ".rds" else csv_ext))
}

# ---- Data -------------------------------------------------------------------------------------------------------
data_sets <- map(set_names(datasets), function(ds) {
  e <- new.env()
  load(paste0("../data/weather_clean_collin_", ds, ".rda"), envir = e)
  vars <- c(targets, setdiff(e$predictor_cols, drop_vars))
  list(daily           = e$weather_cleaned |> select(date, airport, all_of(vars)) |> arrange(airport, date),
       vars            = vars,
       airports        = sort(e$airports),
       target_airports = e$target_airports)
})
all_airports    <- data_sets[[fit_ds]]$airports
target_airports <- data_sets[[fit_ds]]$target_airports
source_airports <- if (network_sources == "all") all_airports else target_airports   # the network block's sources
vars           <- data_sets[[fit_ds]]$vars
years           <- sort(unique(year(data_sets[[fit_ds]]$daily$date)))
fold_years      <- c(years, 0L)              # 0 = the final model, trained on all ten years
stopifnot(identical(data_sets$means$daily[c("date", "airport", targets)], data_sets$none$daily[c("date", "airport", targets)]),
          all(c("tmean", "slp_mean", "hum_mean", "wind_mean") %in% vars))

# ---- Network block ----------------------------------------------------------------------------------------------
net_vars <- intersect(vars, str_remove(net15_keep, "_(l\\d|avg\\d+)$"))   # only the variables the block uses, in the order of vars

# One source airport for one fold: departures from the source's climatology, refitted on the fold's training years,
# summarised over each origin's 15-day window. One row per origin.
net_features <- function(s, excl) {
  d <- filter(data_sets[[fit_ds]]$daily, airport == s) |> select(date, all_of(net_vars))
  stopifnot("days must be consecutive" = all(diff(d$date) == 1))
  f <- window_features(departures(d, fit_normals(d, net_vars, excl)), net_vars)   # network gaps: 0 below, either way
  bind_cols(origin = d$date[window_days:nrow(d)], rename_with(f, \(x) paste0("net_", s, "_", x)))
}

# Parse column names into source, variable and window summary (own columns have source "own")
parse_terms <- function(term) {
  tibble(term     = term,
         block    = if_else(str_starts(term, "net_"), "network", "own"),
         source   = if_else(block == "network", str_extract(term, "(?<=^net_)[A-Z]+"), "own"),
         feature  = str_remove(term, "^net_[A-Z]+_"),
         variable = str_remove(feature, "_(l\\d|avg\\d+)$"),
         summary  = str_extract(feature, "(l\\d|avg\\d+)$"))
}

# The block for every fold: M[[fold]] is an origin x column matrix, values still missing after gap filling set to 0.
# Sources are aligned on the union of their origins (as a full join would, NA where a source lacks an origin), in the
# order of `sources`. The NAs are zeroed inside each worker rather than in a second copy.
build_network <- function(cores = n_cores, sources = source_airports) {
  tabs <- parallel::mclapply(set_names(as.character(fold_years)), function(fy) {
    excl   <- if (fy == "0") integer(0) else as.integer(fy)
    feats  <- map(sources, \(s) net_features(s, excl))
    origin <- sort(unique(do.call(c, map(feats, "origin"))))
    M      <- do.call(cbind, map(feats, \(f) as.matrix(f[names(f) != "origin"])[match(origin, f$origin), , drop = FALSE]))
    rm(feats)
    n_na   <- colSums(is.na(M))
    M[is.na(M)] <- 0
    list(origin = origin, n_na = n_na, M = M)
  }, mc.cores = cores)
  bad <- map_lgl(tabs, \(x) inherits(x, "try-error"))
  if (any(bad)) stop("network block failed: ", as.character(tabs[bad][[1]]))
  origin <- tabs[["0"]]$origin
  cols   <- colnames(tabs[["0"]]$M)
  stopifnot(all(map_lgl(tabs, \(x) identical(x$origin, origin) && identical(colnames(x$M), cols))),
            length(cols) == 6 * length(net_vars) * length(sources))
  terms <- parse_terms(cols)
  stopifnot(!anyNA(terms$source), setequal(terms$variable, net_vars), setequal(unique(terms$source), sources))
  n_na <- tabs[["0"]]$n_na
  M    <- map(tabs, "M")
  rm(tabs)
  list(M = M, origin = origin, cols = cols, terms = terms, n_na = n_na,
       net15_cols = cols[terms$feature %in% net15_keep])
}

# ---- Fitting ----------------------------------------------------------------------------------------------------
# Everything about one airport that does not depend on the fold
airport_inputs <- function(ap, net) {
  raw <- map(data_sets, \(s) filter(s$daily, airport == ap))
  stopifnot("days must be consecutive" = all(diff(raw[[fit_ds]]$date) == 1), identical(raw$means$date, raw$none$date))
  idx  <- window_days:nrow(raw[[fit_ds]])                   # origins with a full 15-day window
  base <- tibble(origin = raw[[fit_ds]]$date[idx]) |>
    mutate(year       = year(origin),
           eval       = mday(origin) == window_days,        # the task's format: origin on the 15th
           first_year = year(origin - (window_days - 1)),
           last_year  = year(origin + max(horizons)))
  raw_feats <- map(set_names(datasets), \(ds) window_features(raw[[ds]], data_sets[[ds]]$vars, leading = impute_own))
  my_net    <- net$cols[!str_starts(net$cols, paste0("net_", ap, "_"))]   # a target airport excludes itself
  list(ap       = ap,
       d        = raw[[fit_ds]],
       idx      = idx,
       base     = base,
       complete = reduce(map(raw_feats, complete.cases), `&`),   # complete in BOTH data sets, as before
       Xraw     = as.matrix(raw_feats[[fit_ds]]),
       my_net   = my_net,
       my_net15  = intersect(net$net15_cols, my_net),
       net_row  = match(base$origin, net$origin))                # NA: origin outside the network table
}

# The estimator for one airport and one fold, on the training rows of the final model
fit_fold <- function(inp, test_year, net) {
  excl  <- if (test_year == 0L) integer(0) else test_year
  coefs <- fit_normals(inp$d, vars, excl)
  Xdep  <- as.matrix(window_features(departures(inp$d, coefs), vars, leading = impute_own, fill_mean = impute_own))
  N     <- net$M[[as.character(test_year)]][inp$net_row, inp$my_net, drop = FALSE]
  N[is.na(N)] <- 0                                         # origins outside the network table: climatology
  tr0   <- inp$complete & span_ok(inp$base, excl)
  te0   <- (impute_own | inp$complete) & inp$base$eval & inp$base$year == test_year
  if (impute_own) Xdep[is.na(Xdep)] <- 0                  # rule 4, test rows only (training rows are complete)
  # Columns constant over the training rows carry only rounding noise after deseasonalising: zero them (see
  # LassoDepartureModel.ipynb, MIA vis_max)
  Xdep[, apply(inp$Xraw[tr0, , drop = FALSE], 2, \(x) max(x) - min(x) < 1e-8)] <- 0
  N[, apply(N[tr0, , drop = FALSE], 2, \(x) max(x) - min(x) < 1e-8)] <- 0
  designs <- list(net15 = cbind(Xdep, N[, inp$my_net15, drop = FALSE]))
  rm(N)

  loyo <- list(); final <- list(); summ <- list()
  for (tg in targets) for (h in horizons) {
    y      <- c(inp$d[[tg]], rep(NA, max(horizons)))[inp$idx + h]
    normal <- drop(normal_at(inp$base$origin + h, coefs[, tg, drop = FALSE]))
    tr <- tr0 & !is.na(y)
    te <- te0 & !is.na(y)
    if (sum(tr) < min_train_rows || (test_year != 0L && sum(te) == 0)) next
    for (m in names(estimators)) {
      X   <- designs[[m]]
      Xtr <- X[tr, , drop = FALSE]
      fit <- glmnet(Xtr, (y - normal)[tr], alpha = 1, nlambda = n_lambda, lambda.min.ratio = lambda_min_ratio)
      summ[[length(summ) + 1]] <- tibble(airport = inp$ap, model = m, target = tg, h = h, test_year = test_year,
                                         n_train = sum(tr), n_test = if (test_year == 0L) 0L else sum(te), n_cols = ncol(X))
      if (test_year == 0L) {
        used <- Matrix::rowSums(fit$beta != 0) > 0           # columns non-zero somewhere on the path
        final[[length(final) + 1]] <- list(model = m, target = tg, h = h, a0 = pad(fit$a0), lambda = pad(fit$lambda),
                                           beta = fit$beta, x_sd = apply(Xtr[, used, drop = FALSE], 2, sd))
      } else {
        P <- path_predict(fit, X[te, , drop = FALSE]) + normal[te]   # temperature scale, every lambda
        colnames(P) <- lambda_cols
        loyo[[length(loyo) + 1]] <- bind_cols(
          tibble(airport = inp$ap, model = m, target = tg, h = h, test_year = test_year, origin = inp$base$origin[te],
                 actual = y[te], normal = round(normal[te], pred_digits)),
          as_tibble(round(P, pred_digits)))
      }
    }
  }
  list(loyo = list_rbind(loyo), final = final, summary = list_rbind(summ))
}

# All folds of one airport, the folds in parallel
fit_airport <- function(ap, net, cores = n_cores) {
  inp <- airport_inputs(ap, net)
  out <- parallel::mclapply(fold_years, \(fy) fit_fold(inp, fy, net), mc.cores = cores, mc.preschedule = FALSE)
  bad <- map_lgl(out, \(o) inherits(o, "try-error"))
  if (any(bad)) stop(ap, ", fold ", fold_years[bad][1], ": ", as.character(out[bad][[1]]))
  list(loyo    = list_rbind(map(out, "loyo")),
       final   = list_flatten(map(out, "final")),
       summary = list_rbind(map(out, "summary")))
}

loyo_template <- function() {
  bind_cols(tibble(airport = character(), model = character(), target = character(), h = integer(),
                   test_year = integer(), origin = as.Date(character()), actual = double(), normal = double()),
            as_tibble(set_names(rep(list(double()), n_lambda), lambda_cols)))
}

# Write one airport's outputs. The .rds is written last and marks the airport as done, so an interrupted task is
# simply rerun.
write_airport <- function(ap, res) {
  walk(c("loyo", "paths"), \(k) dir.create(out_path(k), recursive = TRUE, showWarnings = FALSE))
  loyo <- if (is.null(res$loyo) || nrow(res$loyo) == 0) loyo_template() else res$loyo
  write_csv(loyo, out_path("loyo", ap))
  tmp <- paste0(out_path("paths", ap), ".tmp")
  saveRDS(list(airport = ap, final = res$final, summary = res$summary), tmp)
  invisible(file.rename(tmp, out_path("paths", ap)))
}
airport_done <- function(ap) file.exists(out_path("loyo", ap)) & file.exists(out_path("paths", ap))

# ---- Collecting -------------------------------------------------------------------------------------------------
loyo_types    <- cols(airport = "c", model = "c", target = "c", h = "i", test_year = "i", origin = "D", .default = "d")
weights_types <- cols(airport = "c", model = "c", target = "c", h = "i", i_final = "i", lambda = "d", term = "c",
                      estimate = "d", x_sd = "d")
read_loyo    <- function(aps = all_airports, root = out_dir) {
  list_rbind(map(aps, \(ap) read_csv(out_path("loyo", ap, root), col_types = loyo_types)))
}
read_weights <- function(aps = all_airports, root = out_dir) {
  list_rbind(map(aps, \(ap) read_csv(out_path("weights", ap, root), col_types = weights_types)))
}

# Held-out SSE at every grid position, per estimator x target x lead x held-out year (summed over airports)
year_sse_of <- function(loyo) {
  loyo |>
    group_by(model, target, h, test_year) |>
    summarise(n = n(), across(all_of(lambda_cols), \(p) sum((actual - p)^2)), .groups = "drop")
}

# Pooled choice: year Y gets the position minimising the SSE over the OTHER held-out years; the final model the
# position minimising it over all of them
choose_lambda <- function(year_sse) {
  year_sse |>
    group_by(model, target, h) |>
    group_modify(function(g, key) {
      S <- as.matrix(g[lambda_cols])
      tibble(test_year = g$test_year,
             i_loyo    = map_int(seq_len(nrow(S)), \(r) which.min(colSums(S[-r, , drop = FALSE]))),
             i_final   = which.min(colSums(S)))
    }) |>
    ungroup()
}

# Non-zero final weights at the chosen position (plus the intercept), with each column's training sd
extract_weights <- function(ap, final, choice) {
  i_final <- distinct(choice, model, target, h, i_final)
  rows <- map(final, function(f) {
    i  <- i_final$i_final[i_final$model == f$model & i_final$target == f$target & i_final$h == f$h]
    stopifnot(length(i) == 1)
    b  <- f$beta[, min(i, ncol(f$beta))]
    nz <- b[b != 0]
    tibble(airport = ap, model = f$model, target = f$target, h = f$h, i_final = i, lambda = f$lambda[i],
           term = c("(Intercept)", names(nz)), estimate = signif(c(f$a0[i], unname(nz)), 8),
           x_sd = signif(c(NA, f$x_sd[names(nz)]), 8))
  })
  if (length(rows) == 0) {
    return(tibble(airport = character(), model = character(), target = character(), h = integer(), i_final = integer(),
                  lambda = double(), term = character(), estimate = double(), x_sd = double()))
  }
  list_rbind(rows)
}

# Stage 2: needs every airport's stage-1 outputs
collect_outputs <- function() {
  missing <- all_airports[!airport_done(all_airports)]
  if (length(missing) > 0) stop(length(missing), " airports have no stage-1 outputs: ", paste(missing, collapse = " "))
  choice <- choose_lambda(year_sse_of(read_loyo()))
  write_csv(choice, file.path(out_dir, "lambda_choice.csv"))
  dir.create(out_path("weights"), recursive = TRUE, showWarnings = FALSE)
  summaries <- list()
  for (ap in all_airports) {
    p <- readRDS(out_path("paths", ap))
    write_csv(extract_weights(ap, p$final, choice), out_path("weights", ap))
    summaries[[ap]] <- p$summary
  }
  write_csv(list_rbind(summaries), file.path(out_dir, "fit_summary.csv"))
  invisible(choice)
}

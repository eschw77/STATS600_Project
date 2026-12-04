# Step 3 of the validation run: forecast days 16-20 of the new data with the final model and compute the test MSE.
#
# Usage, from the repository root, after prepare_data.R and impute_data.R:
#   Rscript ValidationRun/predict_new_data.R [dir] [--in-sample]         (dir defaults to ValidationRun/prepared)
#
# The model is the slides' final model (net5: own window + 5 features from each of the 97 other airports, imputed own
# windows). Nothing is fitted here. Everything it needs was learned from the 2005-2014 training data:
#   weights      outputs/lasso_full_network_98_imputed/weights/<AP>.csv, rows with model == "net5". These come from the
#                fit on ALL ten training years (test_year 0), not from the leave-one-year-out (LOYO) fits, so the new
#                data is a pure test set. One intercept and the non-zero weights per temperature x lead.
#   lambda       already inside those weights. For each temperature x lead, each of the 16 grid positions (fractions of
#                lambda_max) was scored by its squared error summed over the ten held-out years and all 98 airports. The
#                lowest total wins (i_final). All airports share that position; each applies it to its own lambda_max.
#                The per-year picks (i_loyo) are not used here, only in the reported LOYO MSE.
#   climatology  normals.rds from prepare_data.R, fitted on the training years only
# Forecast = climatology on the target day + intercept + sum(weight x feature).
#
# The test MSE is comparable with the LOYO MSE of the slides (35.6 on the target airports), but not the same quantity:
# LOYO scores nine-year models on the left-out training year, this scores the ten-year model on new data.
#
# If any new date falls inside the training period the MSE would be in-sample, so the script stops. --in-sample
# overrides that for testing the code on training data; its output is labelled and must not be reported.
#
# Reads features_imputed.rds, normals.rds and actuals.csv. Writes, in the same directory:
#   predictions.csv  every forecast: airport, target, h, origin, date, actual (NA: not scored), normal, pred
#   test_mse.csv     MSE and skill against climatology, by airport group, temperature and forecast day

source("ValidationRun/prepare_data.R")

weights_dir   <- "outputs/lasso_full_network_98_imputed/weights"
target_labels <- c(tmax = "Max temp", tmean = "Mean temp", tmin = "Min temp")

read_final_weights <- function(airports) {
  files <- file.path(weights_dir, paste0(airports, ".csv"))
  if (!all(file.exists(files))) stop("no weights for ", paste(airports[!file.exists(files)], collapse = " "))
  w <- map(files, \(f) read_csv(f, show_col_types = FALSE, progress = FALSE,
                                col_types = cols(.default = "c", h = "i", estimate = "d"))) |>
    list_rbind() |>
    filter(model == "net5")
  models <- filter(w, term == "(Intercept)") |> count(airport, target, h)
  stopifnot("expected one model per airport x temperature x lead" =
              nrow(models) == length(airports) * length(targets) * length(horizons) && all(models$n == 1))
  w
}

# Forecasts of one airport for every origin, temperature and lead
predict_airport <- function(ap, features, normals, weights) {
  own <- filter(features$own, airport == ap)
  net <- select(features$network, origin, !starts_with(paste0("net_", ap, "_")))      # an airport is not its own source
  stopifnot(identical(own$origin, net$origin))
  X <- cbind("(Intercept)" = 1, as.matrix(select(own, -airport, -origin)), as.matrix(select(net, -origin)))
  expand_grid(target = targets, h = horizons) |>
    pmap(function(target, h) {
      w <- weights[weights$target == target & weights$h == h, ]
      stopifnot("a weight has no matching feature" = all(w$term %in% colnames(X)))
      normal <- drop(normal_at(own$origin + h, normals[[ap]][, target, drop = FALSE]))
      tibble(airport = ap, target = target, h = h, origin = own$origin, date = own$origin + h, normal = normal,
             pred = normal + drop(X[, w$term, drop = FALSE] %*% w$estimate))
    }) |>
    list_rbind()
}

# MSE and skill against climatology in the layout of the slides. p: airport, target, h, actual, normal, pred.
# Every row and column of the table is a mean over the forecasts in it; unobserved actuals are not scored.
mse_table <- function(p, target_airports) {
  p <- filter(p, !is.na(actual)) |> mutate(se = (actual - pred)^2, se_clim = (actual - normal)^2)
  groups <- list(filter(p, airport %in% target_airports), p)
  names(groups) <- c(paste(length(target_airports), "target airports"), paste("All", n_distinct(p$airport), "airports"))
  map(groups, function(g) {
    bind_rows(mutate(g, row = unname(target_labels[target])), mutate(g, row = "All three")) |>
      (\(d) bind_rows(mutate(d, day = paste("Day", 15 + h)), mutate(d, day = "All days")))() |>
      summarise(n = n(), MSE = mean(se), MSE_clim = mean(se_clim), .by = c(row, day)) |>
      mutate(skill = 1 - MSE / MSE_clim)
  }) |>
    list_rbind(names_to = "airports")
}
print_mse <- function(tab) {
  for (g in unique(tab$airports)) {
    cat("\n==", g, "== MSE (°F²), skill vs climatology in brackets\n")
    filter(tab, airports == g) |>
      mutate(cell = sprintf("%.1f (%.2f)", MSE, skill)) |>
      select(row, day, cell) |>
      pivot_wider(names_from = day, values_from = cell) |>
      relocate("All days", .after = last_col()) |>
      print(width = Inf)
  }
}

predict_main <- function(args) {
  in_sample <- "--in-sample" %in% args
  args <- setdiff(args, "--in-sample")
  dir  <- if (length(args) >= 1) args[1] else "ValidationRun/prepared"
  need <- file.path(dir, c("features_imputed.rds", "normals.rds", "actuals.csv"))
  if (!all(file.exists(need))) stop("run prepare_data.R and impute_data.R first: missing ", paste(need[!file.exists(need)], collapse = ", "))
  features <- readRDS(need[1])
  normals  <- readRDS(need[2])
  actuals  <- read_csv(need[3], show_col_types = FALSE, col_types = cols(airport = "c", origin = "D", h = "i", date = "D", .default = "d"))

  e <- new.env()
  load("data/weather_clean_collin_none.rda", envir = e)
  trained <- range(e$weather_cleaned$date)
  used    <- c(features$network$origin - (window_days - 1), actuals$date)       # first and forecast days of every window
  if (any(used >= trained[1] & used <= trained[2])) {
    if (!in_sample) stop("the new data overlaps the training period (", trained[1], " to ", trained[2],
                         "), so its MSE would not be a test error. --in-sample overrides this, for testing only.")
    cat("*** IN-SAMPLE RUN: the data overlaps the training period. Do not report these numbers. ***\n")
  }

  aps     <- names(normals)
  weights <- read_final_weights(aps) |> split(~ airport)
  preds <- map(aps, \(ap) predict_airport(ap, features, normals, weights[[ap]])) |>
    list_rbind() |>
    left_join(pivot_longer(select(actuals, -h), all_of(targets), names_to = "target", values_to = "actual"),
              by = c("airport", "origin", "date", "target")) |>
    relocate(actual, .before = normal)
  stopifnot(!anyNA(preds$pred), nrow(preds) == length(aps) * length(targets) * nrow(features$network) * length(horizons))
  write_csv(preds, file.path(dir, "predictions.csv"))
  cat("Forecasts:", nrow(preds), "(", nrow(features$network), "origins x", length(aps), "airports x 3 temperatures x 5 days );",
      "not scored, actual missing:", sum(is.na(preds$actual)), "\n")
  if (all(is.na(preds$actual))) {
    cat("Forecast-only run: days 16-20 are blank in this data, so there is no MSE. Forecasts are in",
        file.path(dir, "predictions.csv"), "\n")
    return(invisible(preds))
  }
  tab <- mse_table(preds, e$target_airports) |> mutate(in_sample = in_sample)
  write_csv(tab, file.path(dir, "test_mse.csv"))
  print_mse(tab)
  cat("\nWrote predictions.csv and test_mse.csv in", dir, "\n")
}

if (sys.nframe() == 0) predict_main(commandArgs(trailingOnly = TRUE))

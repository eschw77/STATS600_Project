# Step 1 of the validation run: apply the training data's cleaning and feature engineering to new data.
#
# Usage, from the repository root:
#   Rscript ValidationRun/prepare_data.R <new_data.rda> [out_dir]        (out_dir defaults to ValidationRun/prepared)
#
# The new data must look like data/weather.rda: one data frame, dates as row names, columns named AIRPORT_Variable.
# Days may be absent; they are treated as missing.
#
# Cleaning follows EDA/DataCleaning.ipynb, steps A1-A6, plus wind_ns and wind_ew (the "none" data set, which the final
# model uses). Station coordinates (A7) are not model inputs and are skipped.
#
# No information after day 15 reaches the features. The only cleaning rule that looks at other days is the spike check
# (A6), so it is run twice:
#   inputs   on days 1-15 of each month alone. Days 1 and 15 have only one neighbour there and are never flagged.
#   actuals  on the whole series, as in training.
#
# The climatology is fitted on the 2005-2014 training data only. Features are those of FinalModel/full_network_pipeline.R
# with FULLNET_IMPUTE=0: gaps of up to max_fill days are carried forward inside the window and everything else stays NA.
# The imputation rules are step 2 (build_features() takes the `leading` and `fill_mean` switches they need).
#
# Outputs, under out_dir:
#   inputs.rds    cleaned days 1-15, one row per airport-day (step 2 can rebuild the features from it)
#   features.rds  list: own = one row per airport x origin, 126 features; network = one row per origin, 5 per source
#                 airport. An airport's own net_<AP>_ columns must be left out of its model, as in training.
#   normals.rds   climatology coefficients, one matrix per airport
#   actuals.csv   cleaned tmax, tmean, tmin of days 16-20
#   clean_log.csv every value set to NA, with the rule and whether it applied to the inputs, the actuals series or both

suppressPackageStartupMessages(library(tidyverse))
if (!file.exists("FinalModel/lasso_departure_helpers.R")) stop("run this from the repository root")

# ---- Settings (as in FinalModel/full_network_pipeline.R) --------------------------------------------------------
targets     <- c("tmax", "tmean", "tmin")
horizons    <- 1:5
window_days <- 15
n_harmonics <- 2
max_fill    <- 3
n_lambda    <- 16                                # not used here; the helpers file expects it
drop_vars   <- c("gust_max", "wind_dir")
net5_keep   <- c("tmean_l0", "tmean_l1", "tmean_avg5", "slp_mean_l0", "slp_mean_l1")
source("FinalModel/lasso_departure_helpers.R")

# ---- Cleaning rules (as in EDA/DataCleaning.ipynb) --------------------------------------------------------------
var_names <- c(
  Max.TemperatureF = "tmax", Mean.TemperatureF = "tmean", Min.TemperatureF = "tmin",
  Max.Dew.PointF = "dew_max", MeanDew.PointF = "dew_mean", Min.DewpointF = "dew_min",
  Max.Humidity = "hum_max", Mean.Humidity = "hum_mean", Min.Humidity = "hum_min",
  Max.Sea.Level.PressureIn = "slp_max", Mean.Sea.Level.PressureIn = "slp_mean",
  Min.Sea.Level.PressureIn = "slp_min",
  Max.VisibilityMiles = "vis_max", Mean.VisibilityMiles = "vis_mean", Min.VisibilityMiles = "vis_min",
  Max.Wind.SpeedMPH = "wind_max", Mean.Wind.SpeedMPH = "wind_mean", Max.Gust.SpeedMPH = "gust_max",
  PrecipitationIn = "precip", CloudCover = "cloud", Events = "events", WindDirDegrees = "wind_dir"
)
event_types <- c("Fog", "Rain", "Snow", "Thunderstorm", "Hail", "Tornado")
bounds <- tribble(
  ~var,        ~lo,   ~hi,
  "tmax",      -60,   130,
  "tmean",     -60,   130,
  "tmin",      -60,   130,
  "dew_max",   -70,    95,
  "dew_mean",  -70,    95,
  "dew_min",   -70,    95,
  "hum_max",     0,   100,
  "hum_mean",    0,   100,
  "hum_min",     0,   100,
  "slp_max",  27.5,  31.5,
  "slp_mean", 27.5,  31.5,
  "slp_min",  27.5,  31.5,
  "vis_max",     0,    20,
  "vis_mean",    0,    20,
  "vis_min",     0,    20,
  "wind_max",    0,   150,
  "wind_mean",   0,   100,
  "gust_max",    0,   200,
  "precip",      0,    15,
  "cloud",       0,     8,
  "wind_dir",    0,   360
)
spike_thr <- 35

# ---- Loading ----------------------------------------------------------------------------------------------------
# The data frame in an .rda file, with its row names parsed into a `date` column
load_raw <- function(path) {
  e <- new.env()
  load(path, envir = e)
  frames <- keep(ls(e), \(n) is.data.frame(e[[n]]))
  name   <- if ("weather" %in% frames) "weather" else frames
  if (length(name) != 1) stop("expected one data frame in ", path, ", found ", length(frames))
  raw  <- e[[name]]
  # Row names may be month-day only ("1-1", like weather.test.rda). The year only enters the model through yday() in
  # the climatology, so give them a placeholder year: a non-leap one unless 2-29 is present, so yday() is unchanged.
  # 3000 (not a leap year: divisible by 100 but not 400) is obviously not a real year and is far from the training
  # years, so the overlap check in predict_new_data.R passes. 3004 is a leap year.
  rn <- rownames(raw)
  if (all(grepl("^\\d{1,2}-\\d{1,2}$", rn))) {
    year <- if ("2-29" %in% rn) 3004L else 3000L
    message("Row names have no year; using ", year, " as a placeholder (only day of year is used)")
    rownames(raw) <- paste0(year, "-", rn)
  }
  date <- suppressWarnings(ymd(rownames(raw)))
  if (anyNA(date)) stop("row names must be dates like 2005-1-1; first bad one: ", rownames(raw)[is.na(date)][1])
  if (anyDuplicated(date)) stop("duplicated date: ", date[duplicated(date)][1])
  as_tibble(raw) |> mutate(date = date, .before = 1) |> arrange(date)
}

# Match the columns to the training layout: unknown columns are dropped, absent ones added as NA, both with a warning
match_layout <- function(raw, airports) {
  want    <- as.vector(outer(names(var_names), airports, \(v, a) paste0(a, "_", v)))
  absent  <- setdiff(want, names(raw))
  unknown <- setdiff(names(raw), c("date", want))
  if (length(absent) == length(want)) stop("no AIRPORT_Variable columns like those of data/weather.rda")
  some <- \(x) paste0(paste(head(x, 5), collapse = ", "), if (length(x) > 5) ", ..." else "")
  if (length(unknown) > 0) warning(length(unknown), " unknown columns ignored: ", some(unknown), call. = FALSE)
  if (length(absent) > 0)  warning(length(absent), " expected columns absent, set to NA: ", some(absent), call. = FALSE)
  raw[absent] <- NA_character_
  raw[c("date", want)]
}

# ---- Cleaning ---------------------------------------------------------------------------------------------------
# A1-A5: rules that use one airport-day at a time. Returns the panel and the log of removed values.
clean_days <- function(raw) {
  long <- raw |>                                                                                   # A1
    mutate(across(-date, as.character)) |>
    pivot_longer(-date, names_to = c("airport", "var"), names_pattern = "^([A-Z]{3})_(.*)$", values_to = "raw") |>
    mutate(var = unname(var_names[var]), raw = str_trim(raw))

  trace <- long |> filter(var == "precip") |> transmute(date, airport, precip_trace = as.integer(raw == "T"))   # A2
  events <- long |> filter(var == "events") |> select(date, airport, raw)                                       # A3
  for (e in event_types) events[[str_to_lower(e)]] <- as.integer(str_detect(events$raw, e))

  values <- long |>                                                                                # A2, A4
    filter(var != "events") |>
    mutate(text  = if_else(var == "precip" & raw == "T", "0", raw),
           value = suppressWarnings(as.numeric(text))) |>
    left_join(bounds, by = "var") |>
    mutate(out = coalesce(value < lo | value > hi, FALSE))
  odd <- filter(values, is.na(value), !is.na(text), !text %in% c("", "NA"))
  if (nrow(odd) > 0) warning(nrow(odd), " non-numeric values set to NA, e.g. '", odd$text[1], "' in ", odd$airport[1],
                             " ", odd$var[1], call. = FALSE)
  log <- values |> filter(out) |> transmute(date, airport, var, value, reason = "A4: out of bounds")

  panel <- values |>
    mutate(value = if_else(out, NA_real_, value)) |>
    select(date, airport, var, value) |>
    pivot_wider(names_from = var, values_from = value) |>
    left_join(trace, by = c("date", "airport")) |>
    left_join(select(events, -raw), by = c("date", "airport")) |>
    arrange(airport, date)

  log_temps <- function(rows, cols, reason) {
    panel[rows, ] |>
      select(date, airport, all_of(cols)) |>
      pivot_longer(all_of(cols), names_to = "var", values_to = "value") |>
      mutate(reason = reason)
  }
  bad <- which(panel$tmin > panel$tmax)                                                            # A5
  log <- bind_rows(log, log_temps(bad, targets, "A5: min > max"))
  panel[bad, targets] <- NA_real_
  bad <- which(panel$tmean > panel$tmax | panel$tmean < panel$tmin)
  log <- bind_rows(log, log_temps(bad, "tmean", "A5: mean outside [min, max]"))
  panel$tmean[bad] <- NA_real_

  panel <- mutate(panel, wind_ns = cos(wind_dir * pi / 180), wind_ew = sin(wind_dir * pi / 180))
  list(panel = panel, log = filter(log, !is.na(value)))
}

# A6: a temperature more than spike_thr from both the day before and the day after, in the same direction. Neighbours
# are calendar days present in `panel`; a value without both neighbours is never flagged.
remove_spikes <- function(panel) {
  key <- paste(panel$airport, panel$date)
  before <- match(paste(panel$airport, panel$date - 1), key)
  after  <- match(paste(panel$airport, panel$date + 1), key)
  flagged <- map(set_names(targets), function(v) {
    x <- panel[[v]]
    a <- x - x[before]
    b <- x - x[after]
    which((a > spike_thr & b > spike_thr) | (a < -spike_thr & b < -spike_thr))
  })
  log <- imap(flagged, \(i, v) tibble(date = panel$date[i], airport = panel$airport[i], var = v, value = panel[[v]][i],
                                      reason = "A6: spike")) |> list_rbind()
  for (v in targets) panel[[v]][flagged[[v]]] <- NA_real_
  list(panel = panel, log = log)
}

# Model inputs: days 1-15 of every month that has any of them, absent days added as NA
window_panel <- function(panel) {
  first <- sort(unique(floor_date(panel$date[mday(panel$date) <= window_days], "month")))
  grid  <- expand_grid(airport = sort(unique(panel$airport)), first = first, k = seq_len(window_days) - 1) |>
    transmute(airport, date = first + k)
  left_join(grid, panel, by = c("airport", "date"))
}

# ---- Features ---------------------------------------------------------------------------------------------------
# Climatology of every airport, from the training data only (the final model's: no year excluded)
training_normals <- function(train) {
  map(set_names(train$airports), \(ap) fit_normals(filter(train$daily, airport == ap), train$vars))
}

# Own-window and network features at every origin (the 15th). `inputs` comes from window_panel(): 15 consecutive rows
# per airport and month, so every 15th window of the stacked rows is one month's days 1-15.
# leading, fill_mean: imputation switches for the OWN window (see lasso_departure_helpers.R). The network never uses
# them, as in training.
build_features <- function(inputs, normals, vars, leading = FALSE, fill_mean = FALSE) {
  features_of <- function(ap, ...) {
    d    <- filter(inputs, airport == ap)
    rows <- seq(1, nrow(d), by = window_days)
    stopifnot(all(mday(d$date[rows]) == 1), all(mday(d$date[rows + window_days - 1]) == window_days))
    bind_cols(origin = d$date[rows + window_days - 1], window_features(departures(d, normals[[ap]][, vars]), vars, ...)[rows, ])
  }
  aps <- names(normals)
  own <- map(aps, \(ap) features_of(ap, leading = leading, fill_mean = fill_mean) |> mutate(airport = ap, .before = 1)) |>
    list_rbind()
  network <- map(aps, \(ap) features_of(ap) |> select(origin, all_of(net5_keep)) |>
                   rename_with(\(x) paste0("net_", ap, "_", x), -origin)) |>
    reduce(left_join, by = "origin")
  list(own = own, network = network)
}

# Cleaned temperatures of days 16-20
actuals_of <- function(panel, origins) {
  expand_grid(airport = sort(unique(panel$airport)), origin = origins, h = horizons) |>
    mutate(date = origin + h) |>
    left_join(select(panel, airport, date, all_of(targets)), by = c("airport", "date"))
}

# ---- Everything -------------------------------------------------------------------------------------------------
load_training <- function() {
  e <- new.env()
  load("data/weather_clean_collin_none.rda", envir = e)
  list(daily = e$weather_cleaned, airports = sort(e$airports), vars = c(targets, setdiff(e$predictor_cols, drop_vars)))
}

prepare <- function(raw, train = load_training()) {
  cleaned <- clean_days(match_layout(raw, train$airports))
  inputs  <- remove_spikes(window_panel(cleaned$panel))
  full    <- remove_spikes(cleaned$panel)
  normals <- training_normals(train)
  features <- build_features(inputs$panel, normals, train$vars)
  log <- bind_rows(mutate(cleaned$log, applied_to = "both"),
                   full_join(mutate(inputs$log, i = TRUE), mutate(full$log, a = TRUE),
                             by = c("date", "airport", "var", "value", "reason")) |>
                     mutate(applied_to = case_when(is.na(a) ~ "inputs", is.na(i) ~ "actuals series", TRUE ~ "both")) |>
                     select(-i, -a))
  list(inputs = inputs$panel, full = full$panel, features = features, normals = normals,
       actuals = actuals_of(full$panel, sort(unique(features$own$origin))), log = log)
}

main <- function(args) {
  if (length(args) < 1) stop("usage: Rscript ValidationRun/prepare_data.R <new_data.rda> [out_dir]")
  out_dir <- if (length(args) >= 2) args[2] else "ValidationRun/prepared"
  raw <- load_raw(args[1])
  p   <- prepare(raw)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(p$inputs,   file.path(out_dir, "inputs.rds"))
  saveRDS(p$features, file.path(out_dir, "features.rds"))
  saveRDS(p$normals,  file.path(out_dir, "normals.rds"))
  write_csv(p$actuals, file.path(out_dir, "actuals.csv"))
  write_csv(p$log,     file.path(out_dir, "clean_log.csv"))

  own <- as.matrix(select(p$features$own, -airport, -origin))
  net <- as.matrix(select(p$features$network, -origin))
  cat("Read", nrow(raw), "days,", format(min(raw$date)), "to", format(max(raw$date)), "\n")
  cat("Values removed by cleaning:\n"); print(count(p$log, reason, applied_to))
  cat("Origins:", nrow(p$features$network), "x", n_distinct(p$features$own$airport), "airports\n")
  cat("Own-window features:", ncol(own), "columns;", sum(!complete.cases(own)), "of", nrow(own), "rows have a missing value\n")
  cat("Network features:", ncol(net), "columns;", round(100 * mean(is.na(net)), 2), "% missing\n")
  n_miss <- sum(is.na(p$actuals[targets]))
  if (n_miss == 3 * nrow(p$actuals)) cat("Days 16-20 are blank in this data: a forecast-only run, nothing to score\n")
  else cat("Actual temperatures missing on days 16-20:", n_miss, "of", 3 * nrow(p$actuals), "\n")
  cat("Wrote", out_dir, "\n")
}

if (sys.nframe() == 0) main(commandArgs(trailingOnly = TRUE))

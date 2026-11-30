# R fitting backend for evaluate_with_spencer.py. Uses the existing AIC selectors.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(5L, 6L)) stop('Expected: panel.csv output_directory family dew season [horizon]')
script <- sub('^--file=', '', commandArgs()[grepl('^--file=', commandArgs())][1L])
ben_dir <- dirname(normalizePath(script, winslash = '/'))
source(file.path(ben_dir, 'forward_selection_helpers.R'))
source(file.path(ben_dir, 'joint_airport_model.R'))
panel <- read.csv(args[1L], stringsAsFactors = FALSE)
out_dir <- args[2L]
family <- args[3L]
dew <- args[4L] == '1'
season <- args[5L] == '1'
stopifnot(family %in% c('forward', 'joint', 'average', 'differenced'))
panel$date <- as.Date(panel$date)
stopifnot(!anyDuplicated(panel[, c('airport', 'date')]))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Restore calendar gaps as NA; removing a held-out year must not join Dec/Jan lags.
calendar <- data.frame(date = seq(min(panel$date), max(panel$date), by = 'day'))
groups <- lapply(split(panel, panel$airport), function(d) {
  merge(calendar, d[, c('date', 'tmean', 'hum_mean', 'dew_mean')],
        by = 'date', all.x = TRUE, sort = TRUE)
})
lag_daily <- function(x, k) c(rep(NA_real_, k), head(x, -k))
make_examples <- function(d, h) {
  x <- make_forward_examples(d, h)
  x$temp_avg10 <- rowMeans(x[, paste0('temp_lag', 1:10)])
  x$humidity_avg10 <- rowMeans(x[, paste0('humidity_lag', 1:10)])
  x$dew_avg10 <- rowMeans(x[, paste0('dew_lag', 1:10)])
  for (k in 1:10) {
    x[[paste0('temp_x_dew_lag', k)]] <- x[[paste0('temp_lag', k)]] * x[[paste0('dew_lag', k)]]
    x[[paste0('change_lag', k)]] <- x[[paste0('temp_lag', k)]] - lag_daily(d$tmean, h+k)
    x[[paste0('change_x_humidity_lag', k)]] <- x[[paste0('change_lag', k)]] * x[[paste0('humidity_lag', k)]]
  }
  if (family == 'differenced') x$tmean <- x$tmean - x$temp_lag1
  x
}
predictors <- switch(family,
  forward = forward_base_candidates,
  joint = c(forward_base_candidates, paste0('dew_lag', 1:10), paste0('temp_x_dew_lag', 1:10)),
  average = c('temp_lag1', 'temp_avg10', 'humidity_lag1', 'humidity_avg10'),
  differenced = c(paste0('change_lag', 1:10), paste0('humidity_lag', 1:10),
                 paste0('change_x_humidity_lag', 1:10)))
if (dew && family %in% c('forward', 'average')) {
  predictors <- c(predictors, if (family == 'forward') paste0('dew_lag', 1:10) else c('dew_lag1', 'dew_avg10'))
}
if (season && family != 'joint') predictors <- c(predictors, 'annual_sin', 'annual_cos')

coefficients <- metrics <- paths <- list()
record <- function(model, x, airport, h, path = NULL) {
  tag <- paste(airport, h, sep = ':')
  b <- coef(model)
  coefficients[[tag]] <<- data.frame(airport = airport, horizon = h, term = names(b), estimate = as.numeric(b))
  fitted <- as.numeric(predict(model, newdata = x))
  sse <- sum((x$tmean-fitted)^2)
  response_sst <- sum((x$tmean-mean(x$tmean))^2)
  actual_level <- if (family == 'differenced' && h > 0L) x$tmean+x$temp_lag1 else x$tmean
  sst <- sum((actual_level-mean(actual_level))^2)
  metrics[[tag]] <<- data.frame(airport = airport, horizon = h, train_n = nrow(x),
    train_MSE = sse/nrow(x), train_R2 = if (sst > 0) 1-sse/sst else NA_real_,
    train_response_R2 = if (response_sst > 0) 1-sse/response_sst else NA_real_,
    coefficients = model$rank, AIC = AIC(model))
  if (!is.null(path)) {
    path$airport <- airport
    path$horizon <- h
    paths[[tag]] <<- path
  }
}

# A calendar-only fallback keeps missing-input tasks in the score. It is fitted
# only to training years, separately per airport, and every use is exported.
for (airport in names(groups)) {
  d <- groups[[airport]]
  days <- as.numeric(d$date - as.Date('2005-01-01'))
  d$annual_sin <- sin(2*pi*days/365.25)
  d$annual_cos <- cos(2*pi*days/365.25)
  d <- d[is.finite(d$tmean), ]
  stopifnot(nrow(d) > 3L)
  fallback <- lm(tmean ~ annual_sin + annual_cos, data = d)
  stopifnot(fallback$rank == 3L)
  record(fallback, d, airport, 0L)
}

horizons <- if (length(args) == 6L) as.integer(args[6L]) else if (family == 'differenced') 1L else 1:5
stopifnot(all(horizons %in% 1:5), family != 'differenced' || identical(horizons, 1L))
for (h in horizons) {
  if (family == 'joint') {
    pieces <- lapply(names(groups), function(airport) {
      x <- make_examples(groups[[airport]], h)
      x$airport <- airport
      x[complete.cases(x[, c('tmean', predictors, 'annual_sin', 'annual_cos')]),
        c('airport', 'tmean', predictors, 'annual_sin', 'annual_cos')]
    })
    x <- do.call(rbind, pieces)
    stopifnot(setequal(unique(x$airport), names(groups)))
    selection <- fit_grouped_joint_aic(x, predictors)
    record(selection$model, x, '__joint__', h, selection$path)
    rm(x, pieces, selection)
    gc(verbose = FALSE)
  } else {
    for (airport in names(groups)) {
      x <- make_examples(groups[[airport]], h)
      # The existing undifferenced comparisons use common complete rows across
      # the dew/season variants. Retain that convention within each family.
      needed <- if (family %in% c('forward', 'average')) {
        c('tmean', forward_all_candidates)
      } else c('tmean', predictors)
      x <- x[complete.cases(x[, needed]), ]
      stopifnot(nrow(x) > length(predictors) + 2L)
      if (family == 'forward') {
        selection <- forward_aic(predictors, x)
        model <- selection$model
        path <- selection$path
      } else {
        model <- lm(reformulate(predictors, response = 'tmean'), data = x)
        path <- NULL
      }
      stopifnot(model$rank == length(coef(model)), all(is.finite(coef(model))))
      record(model, x, airport, h, path)
    }
  }
  cat('Fitted', family, 'lead', h, '\n')
}
write.csv(do.call(rbind, coefficients), file.path(out_dir, 'coefficients.csv'), row.names = FALSE)
write.csv(do.call(rbind, metrics), file.path(out_dir, 'training_metrics.csv'), row.names = FALSE)
if (length(paths)) write.csv(do.call(rbind, paths), file.path(out_dir, 'selection_paths.csv'), row.names = FALSE)

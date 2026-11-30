# Read saved predictions/scores only. No existing model is fitted or changed.
# Source network_forward_selection.R before calling this file's functions.

network_prediction_keys <- function(d) {
  do.call(paste, c(d[, c('airport', 'target', 'origin_date', 'target_date', 'horizon')], sep = '|'))
}

network_read_predictions <- function(path, protocol, default_target = 'tmean') {
  d <- read.csv(path, stringsAsFactors = FALSE)
  required <- c('airport', 'origin_date', 'target_date', 'horizon', 'actual', 'predicted', 'model')
  if (!all(required %in% names(d))) stop('Unsupported predictions file: ', path)
  if (!'target' %in% names(d)) d$target <- default_target
  d$origin_date <- as.Date(d$origin_date)
  d$target_date <- as.Date(d$target_date)
  # In shifted-window files the fold suffix is authoritative. Offset 15 can
  # otherwise look like an ordinary monthly window at a calendar boundary.
  if ('fold' %in% names(d)) {
    d <- if (protocol == 'rstyle') d[grepl('^rstyle_', d$fold), ] else d[grepl('_off0$', d$fold), ]
  }
  d <- d[d$airport %in% network_target_airports & d$horizon %in% 1:5 &
    format(d$origin_date, '%d') == '15' & is.finite(d$actual) & is.finite(d$predicted), ]
  stopifnot(all(as.integer(d$target_date - d$origin_date) == d$horizon),
    all(as.integer(format(d$target_date, '%d')) == 15L + d$horizon))
  d
}

network_paired_comparison <- function(new, old, source) {
  results <- list()
  for (model in unique(old$model)) {
    b <- old[old$model == model, ]
    stopifnot(!anyDuplicated(network_prediction_keys(b)))
    match_new <- match(network_prediction_keys(b), network_prediction_keys(new))
    matched <- !is.na(match_new)
    if (!any(matched)) next
    b <- b[matched, ]
    a <- new[match_new[matched], ]
    stopifnot(isTRUE(all.equal(as.numeric(a$actual), as.numeric(b$actual))))
    delta <- (a$actual - a$predicted)^2 - (b$actual - b$predicted)^2
    for (h in 1:5) {
      i <- which(a$horizon == h)
      if (!length(i)) next
      months <- format(a$origin_date[i], '%Y-%m')
      # Keep weather-correlated airports/targets together in each month.
      month_delta <- tapply(delta[i], months, mean)
      airport_delta <- tapply(delta[i], a$airport[i], mean)
      wanted <- new$horizon == h & new$target %in% unique(b$target)
      results[[length(results) + 1L]] <- data.frame(model = model, source = source,
        horizon = h, forecast_day = 15L + h, targets = paste(sort(unique(a$target[i])), collapse = ','),
        paired_n = length(i), new_available_n = sum(wanted),
        baseline_available_n = sum(old$model == model & old$horizon == h),
        new_MSE = mean((a$actual[i] - a$predicted[i])^2),
        baseline_MSE = mean((b$actual[i] - b$predicted[i])^2),
        delta_MSE = mean(delta[i]), months = length(month_delta),
        month_delta_SE = if (length(month_delta) > 1L) sd(month_delta) / sqrt(length(month_delta)) else NA_real_,
        airports_won = sum(airport_delta < 0), airports_compared = length(airport_delta))
    }
  }
  network_bind(results)
}

compare_network_forward_selection <- function(project_dir = '.', protocol = c('rstyle', 'loyo'),
    output_dir = NULL) {
  protocol <- match.arg(protocol)
  project_dir <- normalizePath(project_dir, winslash = '/', mustWork = TRUE)
  outputs <- file.path(project_dir, 'outputs')
  if (is.null(output_dir)) output_dir <- file.path(outputs, 'network_forward_selection', protocol)
  new <- network_read_predictions(file.path(output_dir, 'predictions.csv'), protocol)
  stopifnot(nrow(new) > 0L, !anyDuplicated(network_prediction_keys(new)))
  config <- read.csv(file.path(output_dir, 'run_config.csv'), stringsAsFactors = FALSE)
  expected_targets <- strsplit(config$targets, ',', fixed = TRUE)[[1L]]
  years <- as.integer(strsplit(if (protocol == 'rstyle') config$test_years else config$years, ',', fixed = TRUE)[[1L]])
  complete_fits <- length(network_target_airports) * length(expected_targets) * 5L *
    if (protocol == 'rstyle') 1L else length(years)
  fit_count <- nrow(unique(new[, c('fold', 'airport', 'target', 'horizon')]))
  if (fit_count != complete_fits) warning('PARTIAL RUN: ', fit_count, '/', complete_fits,
    ' fits present. Comparisons are provisional and expose their forecast counts.')
  by_horizon <- network_scores(new, c('model', 'horizon', 'forecast_day'))
  write.csv(by_horizon, file.path(output_dir, 'mse_by_horizon.csv'), row.names = FALSE)
  new$year <- as.integer(format(new$target_date, '%Y'))
  by_year_horizon <- network_scores(new, c('model', 'year', 'horizon', 'forecast_day'))
  write.csv(by_year_horizon, file.path(output_dir, 'mse_by_year_horizon.csv'), row.names = FALSE)
  write.csv(network_scores(new, c('model', 'target', 'horizon', 'forecast_day')),
    file.path(output_dir, 'mse_by_target_horizon.csv'), row.names = FALSE)
  if (protocol == 'loyo') {
    by_year <- network_scores(new, c('model', 'fold'))
    write.csv(by_year, file.path(output_dir, 'cv_scores_by_year.csv'), row.names = FALSE)
    cv_summary <- data.frame(model = unique(new$model), folds = nrow(by_year),
      pooled_MSE = mean((new$actual - new$predicted)^2), mean_year_MSE = mean(by_year$MSE),
      upper_quartile_year_MSE = unname(quantile(by_year$MSE, 0.75)),
      year_MSE_SE = if (nrow(by_year) > 1L) sd(by_year$MSE) / sqrt(nrow(by_year)) else NA_real_)
    write.csv(cv_summary, file.path(output_dir, 'cv_summary.csv'), row.names = FALSE)
    by_fold_h <- network_scores(new, c('model', 'fold', 'horizon'))
    stability <- network_bind(lapply(split(by_fold_h, by_fold_h$horizon), function(d) {
      data.frame(model = d$model[1L], horizon = d$horizon[1L], forecast_day = 15L + d$horizon[1L],
        folds = nrow(d), mean_year_MSE = mean(d$MSE), min_year_MSE = min(d$MSE),
        max_year_MSE = max(d$MSE), upper_quartile_year_MSE = unname(quantile(d$MSE, 0.75)))
    }))
    write.csv(stability, file.path(output_dir, 'cv_horizon_stability.csv'), row.names = FALSE)
  }
  paired <- list()
  search_dir <- file.path(outputs, 'ben_spencer_harness', if (protocol == 'rstyle') 'rstyle' else 'chart_matched')
  if (dir.exists(search_dir)) {
    files <- list.files(search_dir, pattern = '^predictions[.]csv$', recursive = TRUE, full.names = TRUE)
    baseline <- list()
    for (file in files) {
      old <- network_read_predictions(file, protocol)
      if (nrow(old)) baseline[[file]] <- old
    }
    if (length(baseline)) paired[[search_dir]] <- network_paired_comparison(new, network_bind(baseline), search_dir)
  }
  # The original `new` harness can also supply standard-window LOYO forecasts.
  if (protocol == 'loyo') {
    folder <- file.path(outputs, 'ben_spencer_harness', 'new')
    for (file in list.files(folder, pattern = '^predictions[.]csv$', recursive = TRUE, full.names = TRUE)) {
      old <- network_read_predictions(file, protocol)
      if (nrow(old)) paired[[file]] <- network_paired_comparison(new, old, file)
    }
  }
  paired <- network_bind(paired)
  if (nrow(paired)) {
    write.csv(paired, file.path(output_dir, 'paired_comparison.csv'), row.names = FALSE)
    # Negative delta_MSE favours this new network forward-selection model.
  }

  # Summary-only baselines get a separate table. They cannot support paired
  # differences or uncertainty estimates, and equal counts do not prove equal keys.
  summaries <- list()
  add <- function(d, source, scope, verified = FALSE) {
    if (!nrow(d)) return(invisible(NULL))
    if (!'n' %in% names(d)) d$n <- NA_integer_
    summaries[[length(summaries) + 1L]] <<- data.frame(model = d$model,
      horizon = d$horizon, forecast_day = 15L + d$horizon, MSE = d$MSE, n = d$n,
      source = source, scope = scope, exact_keys_verified = verified)
  }
  add(by_horizon, file.path(output_dir, 'predictions.csv'),
    paste(protocol, paste(sort(unique(new$target)), collapse = ','), 'new model'))
  all_targets <- setequal(unique(new$target), c('tmax', 'tmean', 'tmin'))
  if (protocol == 'loyo' && all_targets) {
    for (relative in c('lasso_departure/network_error_by_day.csv',
      'lasso_departure/loyo_error_by_day.csv', 'lasso_model/loyo_error_by_day.csv')) {
      file <- file.path(outputs, relative)
      if (!file.exists(file)) next
      d <- read.csv(file, stringsAsFactors = FALSE)
      d <- d[d$airports == '15 target airports', ]
      d$horizon <- d$h
      add(d, file, 'LOYO 2005-2014; tmax,tmean,tmin pooled; saved aggregate')
    }
  }
  if (protocol == 'rstyle' && all_targets && setequal(years, c(2013L, 2014L))) {
    for (relative in c('model_fitting/harmonic_window_mse_by_horizon.csv',
      'model_fitting/lasso_mse_by_horizon.csv', 'model_fitting/ar_benchmark_by_horizon.csv')) {
      file <- file.path(outputs, relative)
      if (!file.exists(file)) next
      d <- read.csv(file, stringsAsFactors = FALSE)
      d <- d[d$airports == '15 target airports', ]
      d$horizon <- d$h
      d$MSE <- d$mse
      add(d, file, '2013-2014 monthly holdout; three targets pooled; eligibility may differ')
    }
  }
  # NN is tmean-only: compare with the tmean slice, never a three-target average.
  nn_file <- file.path(outputs, 'nearest_neighbors', 'rstyle_per_lead_mse.csv')
  if (protocol == 'rstyle' && 'tmean' %in% new$target &&
      setequal(years, c(2013L, 2014L)) && file.exists(nn_file)) {
    d <- read.csv(nn_file, stringsAsFactors = FALSE)
    d <- d[d$airport_set == 'target15' & d$lead != 'all', ]
    d$model <- paste0('nearest_neighbors_', d$variant)
    d$horizon <- as.integer(d$lead)
    d$MSE <- d$mse
    add(d, nn_file, '2013-2014 monthly holdout; tmean only; saved aggregate')
    add(network_scores(new[new$target == 'tmean', ], c('model', 'horizon', 'forecast_day')),
      file.path(output_dir, 'predictions.csv'), '2013-2014 monthly holdout; tmean only; new model')
  }
  summary_table <- network_bind(summaries)
  write.csv(summary_table, file.path(output_dir, 'saved_summary_comparison.csv'), row.names = FALSE)
  # Index other score files without pretending daily rolling tests, different
  # airport sets, shifted windows, and monthly holdouts are interchangeable.
  files <- list.files(outputs, pattern = '[.]csv$', recursive = TRUE, full.names = TRUE)
  files <- files[!grepl('[/\\\\]cache[/\\\\]', files) &
    grepl('mse_by_|error_by_day|comparison[.]csv$|holdout_rmse|pooled_by_', basename(files))]
  write.csv(data.frame(file = files), file.path(output_dir, 'saved_score_inventory.csv'), row.names = FALSE)
  cat('\nNetwork BIC forward selection: MSE for days 16-20\n')
  print(by_horizon, row.names = FALSE)
  if (protocol == 'rstyle') {
    cat('\nMSE separately for each holdout year:\n')
    print(by_year_horizon, row.names = FALSE)
  }
  if (nrow(paired)) {
    cat('\nPaired comparisons (negative delta_MSE favours network forward selection):\n')
    print(paired[, setdiff(names(paired), 'source')], row.names = FALSE)
  }
  invisible(list(mse_by_horizon = by_horizon, paired = paired,
    saved_summaries = summary_table, completed_fits = fit_count, expected_fits = complete_fits))
}

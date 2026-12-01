# Cross-airport extended-BIC (EBIC, Chen & Chen 2008) forward selection. Sourcing this file does not fit.
# The existing BEN models and their selectors are deliberately not modified.

network_target_airports <- c('ABQ', 'ATL', 'BOS', 'DEN', 'DFW', 'DLH', 'DTW',
  'EYW', 'IAD', 'LAN', 'LAX', 'SEA', 'SFO', 'SLC', 'TVC')

# Lag k is day origin - k + 1, so with the origin on day 15 lags 1:15 cover
# days 1-15 of the month: the full information window the task permits.
network_lags <- 1:15

# Candidate inputs come only from these airports: the 15 target airports, so a
# forecast uses no data from any other station.
network_source_airports <- network_target_airports

network_season <- function(dates) {
  angle <- 2 * pi * as.numeric(as.Date(dates) - as.Date('2005-01-01')) / 365.25
  cbind('(Intercept)' = 1, annual_sin = sin(angle), annual_cos = cos(angle))
}

# Extended BIC: Gaussian BIC + 2 * gamma * log(choose(p, k)), where p is the
# number of optional candidates and k = rank - fixed_p optional terms selected.
# gamma = 1 is the standard choice when p >> n. With p = 0 this is plain BIC.
# Override without editing: NETWORK_EBIC_GAMMA=0.5 (0 gives plain BIC).
network_ebic_gamma <- as.numeric(Sys.getenv('NETWORK_EBIC_GAMMA', '1'))
stopifnot(is.finite(network_ebic_gamma), network_ebic_gamma >= 0)
network_gaussian_bic <- function(rss, n, rank, p = 0L, fixed_p = rank,
    gamma = network_ebic_gamma) {
  n * (log(2 * pi) + 1 + log(rss / n)) + log(n) * (rank + 1L) +
    2 * gamma * lchoose(p, rank - fixed_p)
}

# Unlike forward_selection_helpers.R, this permits more candidates than rows.
# Only the CURRENT fitted model needs to have full rank and residual degrees
# of freedom. Each optional coefficient costs log(n) plus the EBIC term.
network_forward_bic <- function(x, y, fixed, max_terms = Inf) {
  x <- as.matrix(x)
  fixed <- as.matrix(fixed)
  stopifnot(nrow(x) == length(y), nrow(fixed) == length(y),
    all(is.finite(x)), all(is.finite(y)), all(is.finite(fixed)),
    !is.null(colnames(x)), !anyDuplicated(colnames(x)),
    !any(colnames(x) %in% colnames(fixed)), max_terms >= 0)
  n <- length(y)
  p <- ncol(x)
  fixed_p <- ncol(fixed)
  fixed_qr <- qr(fixed)
  rank <- ncol(fixed)
  stopifnot(fixed_qr$rank == rank, n > rank + 2L)
  residual <- as.vector(qr.resid(fixed_qr, y))
  # Work in column blocks: all available lagged columns can exceed 40,000.
  # Avoid allocating several full-size temporary matrices at every BIC step.
  chunks <- split(seq_len(ncol(x)), ceiling(seq_len(ncol(x)) / 256L))
  residual_x <- matrix(0, n, ncol(x), dimnames = dimnames(x))
  usable <- logical(ncol(x))
  for (columns in chunks) {
    z <- x[, columns, drop = FALSE]
    projected <- qr.resid(fixed_qr, z)
    scales <- sqrt(colSums(projected^2))
    usable[columns] <- scales > sqrt(.Machine$double.eps) * pmax(1, sqrt(colSums(z^2)))
    residual_x[, columns] <- sweep(projected, 2L, ifelse(usable[columns], scales, 1), '/')
  }
  remaining <- which(usable)
  selected <- integer()
  rss <- sum(residual^2)
  if (rss <= .Machine$double.eps * max(1, sum(y^2))) {
    stop('Response has essentially no variation beyond the forced seasonal terms.')
  }
  current <- network_gaussian_bic(rss, n, rank, p, fixed_p)
  path <- list(data.frame(step = 0L, term = '(forced baseline)', rank = rank,
    RSS = rss, BIC = current, accepted = TRUE))
  reason <- 'no_candidates'
  repeat {
    if (!length(remaining)) break
    if (length(selected) >= max_terms) { reason <- 'max_terms'; break }
    # Never fit a saturated Gaussian model. This is a rank limit, not tuning.
    if (n - rank <= 2L) { reason <- 'residual_df_limit'; break }
    norm2 <- products <- numeric(length(remaining))
    for (positions in split(seq_along(remaining), ceiling(seq_along(remaining) / 256L))) {
      z <- residual_x[, remaining[positions], drop = FALSE]
      norm2[positions] <- colSums(z^2)
      products[positions] <- as.vector(crossprod(z, residual))
    }
    good <- norm2 > 1e-12
    remaining <- remaining[good]
    norm2 <- norm2[good]
    products <- products[good]
    if (!length(remaining)) { reason <- 'rank_exhausted'; break }
    proposed_rss <- pmax(.Machine$double.xmin, rss - products^2 / norm2)
    proposed <- network_gaussian_bic(proposed_rss, n, rank + 1L, p, fixed_p)
    best <- which.min(proposed)
    j <- remaining[best]
    accept <- is.finite(proposed[best]) && proposed[best] < current
    path[[length(path) + 1L]] <- data.frame(step = length(selected) + 1L,
      term = colnames(x)[j], rank = rank + 1L, RSS = proposed_rss[best],
      BIC = proposed[best], accepted = accept)
    if (!accept) { reason <- 'BIC_did_not_decrease'; break }
    q <- residual_x[, j] / sqrt(norm2[best])
    residual <- residual - q * sum(q * residual)
    # Reorthogonalisation controls roundoff among highly correlated lags.
    residual <- residual - q * sum(q * residual)
    for (columns in chunks) {
      z <- residual_x[, columns, drop = FALSE]
      for (pass in 1:2) z <- z - tcrossprod(q, as.vector(crossprod(q, z)))
      residual_x[, columns] <- z
    }
    selected <- c(selected, j)
    rank <- rank + 1L
    rss <- sum(residual^2)
    current <- network_gaussian_bic(rss, n, rank, p, fixed_p)
    path[[length(path)]]$RSS <- rss
    path[[length(path)]]$BIC <- current
    remaining <- remaining[remaining != j]
  }
  design <- cbind(fixed, x[, selected, drop = FALSE])
  fit <- lm.fit(design, y)
  stopifnot(fit$rank == ncol(design), all(is.finite(fit$coefficients)))
  final_rss <- sum(fit$residuals^2)
  final_bic <- network_gaussian_bic(final_rss, n, fit$rank, p, fixed_p)
  stopifnot(abs(final_bic - current) < 1e-5 * max(1, abs(final_bic)))
  structure(list(coefficients = fit$coefficients, selected = colnames(x)[selected],
    fixed_terms = colnames(fixed), rank = fit$rank, n = n, RSS = final_rss,
    BIC = final_bic, path = do.call(rbind, path), stop_reason = reason),
    class = 'network_forward_model')
}

predict.network_forward_model <- function(object, newdata, fixed, ...) {
  design <- cbind(as.matrix(fixed)[, object$fixed_terms, drop = FALSE],
    as.matrix(newdata)[, object$selected, drop = FALSE])
  stopifnot(identical(colnames(design), names(object$coefficients)),
    all(is.finite(design)))
  as.vector(design %*% object$coefficients)
}

# The large production fits use the same algorithm with in-place BLAS updates.
# The base-R implementation above remains an independent numerical reference.
network_forward_bic_blas <- function(x, y, fixed, max_terms = Inf,
    project_dir = '.', progress_file = NULL) {
  project_dir <- normalizePath(project_dir, winslash = '/', mustWork = TRUE)
  venv <- file.path(project_dir, 'ModelFittingScratchWork', 'BEN', '.venv')
  exe <- if (.Platform$OS.type == 'windows') file.path('Scripts', 'python.exe') else file.path('bin', 'python')
  # First existing of: option, ModelFittingScratchWork/BEN/.venv, project-root env/ virtualenv.
  candidates <- c(getOption('network_forward.python', character()),
    file.path(venv, exe), file.path(project_dir, 'env', exe))
  python <- c(candidates[file.exists(candidates)], candidates[1L])[1L]
  if (!file.exists(python)) stop('Set options(network_forward.python=...) to a Python with numpy and scipy.')
  backend <- file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'network_forward_blas.py')
  directory <- tempfile('network_forward_', tmpdir = tempdir())
  dir.create(directory)
  directory <- normalizePath(directory, winslash = '/', mustWork = TRUE)
  temporary_root <- paste0(normalizePath(tempdir(), winslash = '/', mustWork = TRUE), '/')
  stopifnot(startsWith(directory, temporary_root))
  on.exit({
    # This exact generated directory has been verified inside R's temp root.
    if (startsWith(directory, temporary_root)) unlink(directory, recursive = TRUE)
  }, add = TRUE)
  terms <- colnames(x)
  fixed_terms <- colnames(fixed)
  n <- nrow(x)
  p <- ncol(x)
  stopifnot(length(y) == n, nrow(fixed) == n, all(is.finite(y)),
    all(is.finite(fixed)), n > ncol(fixed) + 2L)
  writeLines(sprintf('{"n":%d,"p":%d,"fixed_p":%d,"max_terms":%s,"gamma":%.17g}',
    n, p, ncol(fixed), if (is.finite(max_terms)) as.character(max_terms) else 'null',
    network_ebic_gamma),
    file.path(directory, 'settings.json'))
  writeBin(as.double(x), file.path(directory, 'x.bin'), size = 8L, endian = 'little')
  writeBin(as.double(fixed), file.path(directory, 'fixed.bin'), size = 8L, endian = 'little')
  writeBin(as.double(y), file.path(directory, 'y.bin'), size = 8L, endian = 'little')
  # Release this fit's training-matrix subset before starting the backend.
  rm(x)
  gc(verbose = FALSE)
  arguments <- c(shQuote(backend), shQuote(directory))
  if (!is.null(progress_file)) arguments <- c(arguments, '--progress', shQuote(progress_file))
  log <- file.path(directory, 'backend.log')
  status <- system2(python, arguments, stdout = log, stderr = log)
  if (status != 0L) stop('Network BLAS backend failed:\n', paste(readLines(log, warn = FALSE), collapse = '\n'))
  path <- read.csv(file.path(directory, 'path.csv'), stringsAsFactors = FALSE)
  path$accepted <- as.logical(path$accepted)
  selected <- as.integer(path$index[path$accepted & path$step > 0L]) + 1L
  path$term <- '(forced baseline)'
  optional <- path$step > 0L
  path$term[optional] <- terms[path$index[optional] + 1L]
  path$index <- NULL
  path <- path[, c('step', 'term', 'rank', 'RSS', 'BIC', 'accepted')]
  metrics <- read.csv(file.path(directory, 'metrics.csv'), stringsAsFactors = FALSE)
  b <- scan(file.path(directory, 'coefficients.txt'), quiet = TRUE)
  names(b) <- c(fixed_terms, terms[selected])
  structure(list(coefficients = b, selected = terms[selected], fixed_terms = fixed_terms,
    rank = metrics$rank, n = n, RSS = metrics$RSS, BIC = metrics$BIC,
    path = path, stop_reason = metrics$stop_reason), class = 'network_forward_model')
}

network_daily_panel <- function(weather, variables = NULL) {
  weather <- as.data.frame(weather)
  weather$date <- as.Date(weather$date)
  weather$airport <- as.character(weather$airport)
  if (is.null(variables)) variables <- setdiff(names(weather), c('airport', 'date'))
  non_numeric <- variables[!vapply(weather[variables], function(x) is.numeric(x) || is.logical(x), logical(1))]
  if (length(non_numeric)) stop('Non-numeric weather columns need explicit encoding: ', paste(non_numeric, collapse = ', '))
  stopifnot(all(c('airport', 'date', variables) %in% names(weather)),
    !anyNA(weather$date), !anyNA(weather$airport),
    !anyDuplicated(weather[, c('airport', 'date')]))
  dates <- seq(min(weather$date), max(weather$date), by = 'day')
  airports <- sort(unique(weather$airport))
  values <- matrix(NA_real_, length(dates), length(airports) * length(variables))
  metadata <- expand.grid(variable = variables, source_airport = airports,
    stringsAsFactors = FALSE)
  colnames(values) <- paste(metadata$source_airport, metadata$variable, sep = '__')
  for (airport in airports) {
    rows <- which(weather$airport == airport)
    columns <- which(metadata$source_airport == airport)
    values[match(weather$date[rows], dates), columns] <-
      as.matrix(data.frame(lapply(weather[rows, variables, drop = FALSE], as.numeric)))
  }
  # Percent -> proportion; this does not change BIC's candidate ordering.
  humidity <- grepl('^hum_', metadata$variable)
  values[, humidity] <- values[, humidity, drop = FALSE] / 100
  list(dates = dates, airports = airports, values = values, metadata = metadata)
}

# Requiring complete observations simultaneously at 97 stations can eliminate
# essentially all rows. Impute missing SOURCE values using a station/variable
# seasonal regression fitted to training years only. Never impute responses.
# Finite held-out source observations remain available only at/before origin.
network_impute_sources <- function(panel, training_years) {
  fixed <- network_season(panel$dates)
  training <- as.integer(format(panel$dates, '%Y')) %in% training_years
  filled <- panel$values
  parameters <- vector('list', ncol(filled))
  for (j in seq_len(ncol(filled))) {
    y <- panel$values[, j]
    observed <- training & is.finite(y)
    if (any(observed)) {
      q <- qr(fixed[observed, , drop = FALSE])
      b <- if (q$rank == 3L) as.vector(qr.coef(q, y[observed])) else c(mean(y[observed]), 0, 0)
    } else {
      # An entirely unavailable training series carries no selectable signal.
      # Its training column is constant zero and BIC drops it as aliased.
      b <- c(0, 0, 0)
    }
    missing <- !is.finite(y)
    filled[missing, j] <- as.vector(fixed[missing, , drop = FALSE] %*% b)
    parameters[[j]] <- data.frame(series = colnames(filled)[j],
      train_observed_n = sum(observed), intercept = b[1], annual_sin = b[2], annual_cos = b[3])
  }
  list(values = filled, missing = !is.finite(panel$values),
    parameters = do.call(rbind, parameters))
}

network_lag_block <- function(panel, filled, lags = network_lags) {
  stopifnot(identical(as.integer(lags), seq_len(max(lags))))
  series <- seq_len(ncol(panel$values))
  origins <- seq.int(max(lags), length(panel$dates))
  x <- matrix(NA_real_, length(origins), length(series) * length(lags))
  missing_n <- matrix(0L, length(origins), length(panel$airports),
    dimnames = list(NULL, panel$airports))
  metadata <- panel$metadata[rep(series, each = length(lags)), , drop = FALSE]
  metadata$lag <- rep(lags, times = length(series))
  metadata$term <- paste(metadata$source_airport, metadata$variable,
    paste0('lag', metadata$lag), sep = '__')
  metadata <- metadata[, c('term', 'source_airport', 'variable', 'lag')]
  daily_missing <- vapply(panel$airports, function(a) {
    rowSums(filled$missing[, panel$metadata$source_airport == a, drop = FALSE])
  }, numeric(length(panel$dates)))
  for (lag in lags) {
    rows <- origins - lag + 1L
    columns <- seq.int(lag, ncol(x), by = length(lags))
    x[, columns] <- filled$values[rows, series, drop = FALSE]
    missing_n <- missing_n + daily_missing[rows, , drop = FALSE]
  }
  colnames(x) <- metadata$term
  list(x = x, origins = origins, metadata = metadata, missing_n = missing_n)
}

network_bind <- function(x) {
  if (!length(x)) return(data.frame())
  out <- do.call(rbind, x)
  rownames(out) <- NULL
  out
}

network_scores <- function(predictions, groups) {
  if (!nrow(predictions)) return(data.frame())
  key <- do.call(paste, c(predictions[groups], sep = '|'))
  network_bind(lapply(split(seq_len(nrow(predictions)), key), function(i) {
    d <- predictions[i, ]
    error <- d$actual - d$predicted
    sst <- sum((d$actual - mean(d$actual))^2)
    cbind(d[1L, groups, drop = FALSE], n = nrow(d), MSE = mean(error^2),
      RMSE = sqrt(mean(error^2)), MAE = mean(abs(error)),
      R2 = if (sst > 0) 1 - sum(error^2) / sst else NA_real_)
  }))
}

run_network_forward_selection <- function(project_dir = '.', protocol = c('rstyle', 'loyo'),
    targets = 'tmean', test_years = c(2013L, 2014L),
    evaluation_keys = NULL, output_dir = NULL, max_terms = Inf, resume = TRUE) {
  protocol <- match.arg(protocol)
  project_dir <- normalizePath(project_dir, winslash = '/', mustWork = TRUE)
  stopifnot(length(targets) > 0L, !anyDuplicated(targets),
    all(targets %in% c('tmax', 'tmean', 'tmin')), max_terms >= 0)
  data <- new.env(parent = emptyenv())
  load(file.path(project_dir, 'data', 'weather_clean.rda'), envir = data)
  weather <- data$weather_cleaned
  weather <- weather[as.character(weather$airport) %in% network_source_airports, ]
  panel <- network_daily_panel(weather)
  stopifnot(all(network_target_airports %in% panel$airports),
    setequal(panel$airports, network_source_airports))
  years <- sort(unique(as.integer(format(panel$dates, '%Y'))))
  if (protocol == 'rstyle') stopifnot(all(test_years %in% years))
  folds <- if (protocol == 'rstyle') list(test_years) else as.list(years)
  if (is.null(output_dir)) output_dir <- file.path(project_dir, 'outputs', 'network_forward_selection', protocol)
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(output_dir, 'models'), showWarnings = FALSE)
  dir.create(file.path(output_dir, 'checkpoints'), showWarnings = FALSE)
  # Reuse the existing chart's exact forecast eligibility without changing it.
  if (is.null(evaluation_keys) && protocol == 'loyo') {
    candidate <- file.path(project_dir, 'outputs', 'ben_spencer_harness', 'chart_matched', 'evaluation_keys.csv')
    if (file.exists(candidate)) evaluation_keys <- candidate
  }
  keys <- NULL
  if (!is.null(evaluation_keys)) {
    keys <- read.csv(evaluation_keys, stringsAsFactors = FALSE)
    stopifnot(all(c('airport', 'target', 'origin_date', 'target_date', 'horizon', 'actual') %in% names(keys)))
    keys$origin_date <- as.Date(keys$origin_date)
    keys$target_date <- as.Date(keys$target_date)
    stopifnot(all(keys$target_date - keys$origin_date == keys$horizon),
      all(format(keys$origin_date, '%d') == '15'),
      !anyDuplicated(keys[, c('airport', 'target', 'origin_date', 'horizon')]))
  }
  config <- data.frame(protocol = protocol, targets = paste(targets, collapse = ','),
    airports = paste(network_target_airports, collapse = ','),
    source_airports = paste(panel$airports, collapse = ','),
    years = paste(years, collapse = ','), test_years = paste(test_years, collapse = ','),
    lags = sprintf('1:%d; lag1=origin; lag%d=origin-%d', max(network_lags),
      max(network_lags), max(network_lags) - 1L),
    criterion = paste0('Extended BIC (gamma=', network_ebic_gamma, ')'),
    max_terms = max_terms, predictor_variables = paste(unique(panel$metadata$variable), collapse = ','),
    own_airport_inputs = TRUE, forced_terms = 'intercept,annual_sin,annual_cos',
    missing_source_policy = 'training-only station/variable seasonal OLS',
    evaluation_keys = if (is.null(evaluation_keys)) '' else normalizePath(evaluation_keys, winslash = '/'),
    stringsAsFactors = FALSE)
  write.csv(config, file.path(output_dir, 'run_config.csv'), row.names = FALSE)
  signature <- list(config = config,
    data_md5 = unname(tools::md5sum(file.path(project_dir, 'data', 'weather_clean.rda'))),
    source_md5 = unname(tools::md5sum(file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'network_forward_selection.R'))),
    backend_md5 = unname(tools::md5sum(file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'network_forward_blas.py'))),
    keys_md5 = if (is.null(evaluation_keys)) '' else unname(tools::md5sum(evaluation_keys)))
  predictions <- paths <- coefficients <- metrics <- progress <- list()
  total_fits <- length(folds) * length(targets) * 5L * length(network_target_airports)
  run_started <- Sys.time()
  cat('Starting', protocol, ':', total_fits, 'fits;', length(network_target_airports),
    'scored airports;', length(panel$airports), 'source airports per fit.\n')
  for (held in folds) {
    training_years <- setdiff(years, held)
    fold <- if (protocol == 'rstyle') paste0('rstyle_', paste(held, collapse = '_')) else paste0(held, '_off0')
    filled <- network_impute_sources(panel, training_years)
    write.csv(filled$parameters, file.path(output_dir, paste0('imputation_', fold, '.csv')), row.names = FALSE)
    in_training <- as.integer(format(panel$dates, '%Y')) %in% training_years
    excluded_prefix <- c(0L, cumsum(!in_training))
    block <- network_lag_block(panel, filled)
    write.csv(block$metadata, file.path(output_dir, 'candidate_features.csv'), row.names = FALSE)
    window_start <- max(network_lags) - 1L
    for (target in targets) {
      for (h in 1:5) {
        target_rows <- block$origins + h
        inside <- target_rows <= length(panel$dates)
        # Entire history window AND target interval must lie in training years.
        train_window <- rep(FALSE, length(target_rows))
        ii <- which(inside)
        train_window[ii] <- excluded_prefix[target_rows[ii] + 1L] -
          excluded_prefix[block$origins[ii] - window_start] == 0L
        fixed <- network_season(panel$dates[pmin(target_rows, length(panel$dates))])
        monthly <- format(panel$dates[block$origins], '%d') == '15' &
          as.integer(format(panel$dates[block$origins], '%Y')) %in% held & inside
        for (airport in network_target_airports) {
          keep <- rep(TRUE, ncol(block$x))
          stopifnot(sum(keep) == length(panel$airports) *
              length(unique(panel$metadata$variable)) * length(network_lags),
            any(block$metadata$source_airport[keep] == airport),
            identical(sort(unique(block$metadata$lag)), network_lags))
          response_col <- match(paste(airport, target, sep = '__'), colnames(panel$values))
          y <- panel$values[pmin(target_rows, nrow(panel$values)), response_col]
          train <- which(train_window & is.finite(y))
          test <- which(monthly & is.finite(y))
          if (!is.null(keys)) {
            ref <- keys[keys$airport == airport & keys$target == target & keys$horizon == h &
              as.integer(format(keys$target_date, '%Y')) %in% held, ]
            test <- test[panel$dates[block$origins[test]] %in% ref$origin_date]
            stopifnot(length(test) == nrow(ref))
            truth <- ref$actual[match(panel$dates[block$origins[test]], ref$origin_date)]
            stopifnot(isTRUE(all.equal(as.numeric(y[test]), as.numeric(truth))))
          }
          if (!length(test)) stop('No test forecasts for ', airport, '/', target, '/', h, '/', fold)
          id <- paste(fold, airport, target, paste0('h', h), sep = '__')
          fit_started <- Sys.time()
          checkpoint <- file.path(output_dir, 'checkpoints', paste0(id, '.rds'))
          model_file <- file.path(output_dir, 'models', paste0(id, '.rds'))
          cached <- if (resume && file.exists(checkpoint) && file.exists(model_file)) readRDS(checkpoint) else NULL
          reused <- !is.null(cached) && identical(cached$signature, signature)
          if (reused) {
            predictions[[id]] <- cached$predictions
            paths[[id]] <- cached$path
            coefficients[[id]] <- cached$coefficients
            metrics[[id]] <- cached$metrics
          } else {
            cat('Fitting', length(predictions) + 1L, '/', total_fits, ':', fold, airport,
              target, 'lead', h, '; rows', length(train), '; candidates', sum(keep), '\n')
            selection <- network_forward_bic_blas(block$x[train, keep, drop = FALSE],
              y[train], fixed[train, , drop = FALSE], max_terms = max_terms,
              project_dir = project_dir,
              progress_file = file.path(output_dir, 'active_selection.csv'))
            source_metadata <- block$metadata[keep, ]
            saveRDS(list(model = selection, source_features = source_metadata,
              target_airport = airport, target = target, horizon = h, training_years = training_years,
              imputation = filled$parameters, lags = network_lags), model_file)
            p <- predict(selection, block$x[test, keep, drop = FALSE], fixed = fixed[test, , drop = FALSE])
            predictions[[id]] <- data.frame(model = 'network_forward_EBIC', protocol = protocol,
              fold = fold, airport = airport, target = target, horizon = h, forecast_day = 15L + h,
              origin_date = panel$dates[block$origins[test]], target_date = panel$dates[target_rows[test]],
              actual = y[test], predicted = p,
              imputed_source_values = rowSums(block$missing_n[test, , drop = FALSE]))
            tags <- data.frame(fold = fold, airport = airport, target = target, horizon = h)
            paths[[id]] <- cbind(tags, selection$path)
            b <- selection$coefficients
            coefficients[[id]] <- cbind(tags, data.frame(term = names(b), estimate = as.numeric(b),
              forced = names(b) %in% selection$fixed_terms))
            metrics[[id]] <- cbind(tags, train_n = length(train), test_n = length(test),
              candidates = sum(keep), selected_terms = length(selection$selected), rank = selection$rank,
              train_MSE = selection$RSS / length(train), BIC = selection$BIC,
              stop_reason = selection$stop_reason)
            saveRDS(list(signature = signature, predictions = predictions[[id]], path = paths[[id]],
              coefficients = coefficients[[id]], metrics = metrics[[id]]), checkpoint)
          }
          elapsed <- as.numeric(difftime(Sys.time(), fit_started, units = 'secs'))
          fit_mse <- mean((predictions[[id]]$actual - predictions[[id]]$predicted)^2)
          progress[[id]] <- data.frame(completed = length(predictions), total = total_fits,
            fold = fold, airport = airport, target = target, horizon = h,
            selected_terms = metrics[[id]]$selected_terms, test_MSE = fit_mse,
            elapsed_seconds = elapsed, reused = reused,
            finished_utc = format(Sys.time(), tz = 'UTC', usetz = TRUE))
          cat(if (reused) 'Reused' else 'Completed', length(predictions), '/', total_fits,
            ':', airport, target, 'day', 15L + h, '; selected', metrics[[id]]$selected_terms,
            '; test MSE', round(fit_mse, 3), '; seconds', round(elapsed, 1), '\n')
          # Each completed fit is recoverable even if a long run is interrupted.
          write.csv(network_bind(predictions), file.path(output_dir, 'predictions.csv'), row.names = FALSE)
          write.csv(network_bind(metrics), file.path(output_dir, 'training_metrics.csv'), row.names = FALSE)
          write.csv(network_bind(paths), file.path(output_dir, 'selection_paths.csv'), row.names = FALSE)
          write.csv(network_bind(coefficients), file.path(output_dir, 'coefficients.csv'), row.names = FALSE)
          write.csv(network_bind(progress), file.path(output_dir, 'progress.csv'), row.names = FALSE)
          write.csv(network_scores(network_bind(predictions), c('model', 'horizon', 'forecast_day')),
            file.path(output_dir, 'mse_by_horizon.csv'), row.names = FALSE)
        }
        cat('Finished all 15 airports:', fold, target, 'day', 15L + h, '\n')
      }
    }
    rm(block)
    gc(verbose = FALSE)
  }
  cat('TRAINING COMPLETE:', protocol, ';', total_fits, 'fits across all 15 target airports.\n')
  p <- network_bind(predictions)
  for (name in c('horizon', 'airport_horizon', 'target_horizon', 'fold_horizon')) {
    groups <- switch(name, horizon = c('model', 'horizon', 'forecast_day'),
      airport_horizon = c('model', 'airport', 'horizon', 'forecast_day'),
      target_horizon = c('model', 'target', 'horizon', 'forecast_day'),
      fold_horizon = c('model', 'fold', 'horizon', 'forecast_day'))
    write.csv(network_scores(p, groups), file.path(output_dir, paste0('mse_by_', name, '.csv')), row.names = FALSE)
  }
  cat('MSE COMPLETE:', protocol, '; days 16-20; elapsed minutes',
    round(as.numeric(difftime(Sys.time(), run_started, units = 'mins')), 2), '\n')
  write.csv(data.frame(protocol = protocol, completed_fits = total_fits,
    finished_utc = format(Sys.time(), tz = 'UTC', usetz = TRUE)),
    file.path(output_dir, 'run_complete.csv'), row.names = FALSE)
  invisible(list(predictions = p, comparison = network_scores(p, c('model', 'horizon', 'forecast_day')),
    config = config, output_dir = output_dir))
}

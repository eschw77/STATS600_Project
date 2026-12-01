joint_model_helpers <- file.path(normalizePath(c('.', '..', '../..')[file.exists(file.path(c('.', '..', '../..'), 'data', 'weather_clean.rda'))][1L], winslash = '/'), 'ModelFittingScratchWork', 'BEN', 'joint_airport_model.R')
source(joint_model_helpers)

joint_metrics <- function(model, data) {
  predicted <- as.numeric(predict(model, newdata = data))
  error <- data$tmean - predicted
  sse <- sum(error^2)
  sst <- sum((data$tmean - mean(data$tmean))^2)
  within_sst <- sum((data$tmean - ave(data$tmean, data$airport, FUN = mean))^2)
  persistence_sse <- sum((data$tmean - data$temp_lag1)^2)
  data.frame(n = nrow(data), MSE = mean(error^2),
    R2 = if (sst > 0) 1 - sse/sst else NA_real_,
    R2_within_airport = if (within_sst > 0) 1 - sse/within_sst else NA_real_,
    RMSE = sqrt(mean(error^2)), MAE = mean(abs(error)),
    skill_vs_persistence = if (persistence_sse > 0) 1 - sse/persistence_sse else NA_real_)
}

plot_joint_airport <- function(results, airport_code) {
  old <- par(mfrow = c(5, 1), mar = c(3, 4, 3, 1))
  on.exit(par(old))
  for (h in 1:5) {
    x <- results$predictions[results$predictions$airport == airport_code & results$predictions$horizon == h, ]
    plot(x$target_date, x$actual, pch = 16, cex = 0.3, ylim = range(c(x$actual, x$predicted)),
      xlab = 'Target date (2013-2014)', ylab = 'Mean temperature (F)',
      main = paste(airport_code, ': joint model,', h, 'day(s) ahead'))
    points(x$target_date, x$predicted, pch = 3, cex = 0.35, col = 'steelblue')
    legend('topleft', c('Actual', 'Forecast'), pch = c(16, 3), col = c('black', 'steelblue'), bty = 'n', cex = 0.75)
  }
}

run_joint_forward_selection <- function(project_dir = '.', evaluation_airports = NULL) {
  project_dir <- normalizePath(project_dir, winslash = '/', mustWork = TRUE)
  source(file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'forward_selection_helpers.R'), local = TRUE)
  data_env <- new.env()
  load(file.path(project_dir, 'data', 'weather_clean.rda'), envir = data_env)
  airports <- sort(unique(as.character(data_env$weather_cleaned$airport)))
  if (is.null(evaluation_airports)) evaluation_airports <- c('ABQ', 'ATL', 'BOS', 'DEN', 'DFW', 'DLH', 'DTW', 'EYW',
                'IAD', 'LAN', 'LAX', 'SEA', 'SFO', 'SLC', 'TVC')
  stopifnot(!anyDuplicated(evaluation_airports), all(evaluation_airports %in% airports))
  forced_terms <- c(paste0('airport_', airports), paste0('sin_', airports), paste0('cos_', airports))
  candidates <- c(forward_base_candidates, paste0('dew_lag', 1:10), paste0('temp_x_dew_lag', 1:10))
  stopifnot(length(forced_terms) == 3L * length(airports), length(candidates) == 50L)
  make_airport_examples <- function(airport, h) {
    raw <- as.data.frame(data_env$weather_cleaned[data_env$weather_cleaned$airport == airport,
                                                c('date', 'tmean', 'hum_mean', 'dew_mean')])
    raw <- raw[order(raw$date), ]
    d <- make_forward_examples(raw, h)
    d$airport <- airport
    for (k in 1:10) d[[paste0('temp_x_dew_lag', k)]] <- d[[paste0('temp_lag', k)]] * d[[paste0('dew_lag', k)]]
    d
  }
  examples <- setNames(lapply(1:5, function(h) {
    do.call(rbind, lapply(evaluation_airports, function(airport) make_airport_examples(airport, h)))
  }), as.character(1:5))
  valid_test_keys <- Reduce(intersect, lapply(examples, function(d) {
    ok <- d$target_date >= as.Date('2013-01-01') & d$target_date < as.Date('2015-01-01') &
      complete.cases(d[, c('tmean', candidates)])
    paste(d$airport[ok], d$target_date[ok])
  }))
  models <- paths <- metrics <- airport_metrics <- year_metrics <- predictions <- coefficients <- coverage <- training_coverage <- list()
  for (h in 1:5) {
    cat('Fitting joint horizon', h, 'on', length(airports), 'airports; evaluating', length(evaluation_airports), '...\n')
    target_examples <- examples[[as.character(h)]]
    test <- target_examples[paste(target_examples$airport, target_examples$target_date) %in% valid_test_keys, ]
    train_end <- min(as.Date('2012-12-31'), min(test$origin_date))
    train <- do.call(rbind, lapply(airports, function(airport) {
      d <- make_airport_examples(airport, h)
      d[d$target_date <= train_end & complete.cases(d[, c('tmean', candidates)]), ]
    }))
    stopifnot(max(train$target_date) <= min(test$origin_date),
              all(test$origin_date == test$target_date - h),
              setequal(unique(train$airport), airports), setequal(unique(test$airport), evaluation_airports))
    training_coverage[[as.character(h)]] <- data.frame(airport = airports, horizon = h,
      train_n = as.integer(table(factor(train$airport, levels = airports))), train_end = as.character(train_end))
    selection <- fit_grouped_joint_aic(train, candidates, selector = forward_aic)
    model <- selection$model
    stopifnot(all(forced_terms %in% names(coef(model))), !('(Intercept)' %in% names(coef(model))))
    id <- paste0('h', h)
    models[[id]] <- model
    paths[[id]] <- selection$path
    fit_scores <- joint_metrics(model, train)
    test_scores <- joint_metrics(model, test)
    names(fit_scores) <- paste0('train_', names(fit_scores))
    names(test_scores) <- paste0('test_', names(test_scores))
    metrics[[id]] <- cbind(data.frame(horizon = h, coefficients = model$rank,
      forced_coefficients = length(forced_terms), selected_terms = model$rank - length(forced_terms),
      criterion = 'AIC', AIC = AIC(model), train_end = as.character(max(train$target_date)),
      training_airports = length(airports), evaluation_airports = length(evaluation_airports)), fit_scores, test_scores)
    predictions[[id]] <- data.frame(airport = test$airport, horizon = h,
      origin_date = test$origin_date, target_date = test$target_date, actual = test$tmean,
      persistence = test$temp_lag1, predicted = as.numeric(predict(model, newdata = test)))
    values <- coef(summary(model))
    coefficients[[id]] <- data.frame(horizon = h, term = rownames(values), forced = rownames(values) %in% forced_terms,
      estimate = values[, 1], standard_error = values[, 2], t_statistic = values[, 3], p_value = values[, 4], row.names = NULL)
    for (airport in evaluation_airports) {
      airport_train <- train[train$airport == airport, ]
      airport_test <- test[test$airport == airport, ]
      a <- joint_metrics(model, airport_train)
      b <- joint_metrics(model, airport_test)
      names(a) <- paste0('train_', names(a))
      names(b) <- paste0('test_', names(b))
      key <- paste(airport, h)
      airport_metrics[[key]] <- cbind(data.frame(airport = airport, horizon = h), a, b)
      coverage[[key]] <- data.frame(airport = airport, horizon = h, train_n = nrow(airport_train),
        test_n = nrow(airport_test), train_end = as.character(max(airport_train$target_date)))
      for (year in c('2013', '2014')) {
        year_metrics[[paste(key, year)]] <- cbind(data.frame(airport = airport, horizon = h, year = year),
          joint_metrics(model, airport_test[format(airport_test$target_date, '%Y') == year, ]))
      }
    }
  }
  bind <- function(x) { out <- do.call(rbind, x); rownames(out) <- NULL; out }
  results <- list(models_by_horizon = models, selection_paths = paths, comparison = bind(metrics),
    by_airport = bind(airport_metrics), by_year = bind(year_metrics), predictions = bind(predictions),
    coefficients = bind(coefficients), coverage = bind(coverage), forced_terms = forced_terms,
    candidates = candidates, criterion = 'AIC', training_airports = airports,
    evaluation_airports = evaluation_airports, training_coverage = bind(training_coverage))
  output_dir <- file.path(project_dir, 'outputs', 'joint_model_with_forward_selection')
  dir.create(file.path(output_dir, 'plots'), recursive = TRUE, showWarnings = FALSE)
  results$output_dir <- output_dir
  for (name in c('comparison', 'by_airport', 'by_year', 'predictions', 'coefficients', 'coverage', 'training_coverage')) {
    write.csv(results[[name]], file.path(output_dir, paste0(name, '.csv')), row.names = FALSE)
  }
  path_table <- do.call(rbind, lapply(names(paths), function(id) data.frame(id = id, paths[[id]])))
  write.csv(path_table, file.path(output_dir, 'selection_paths.csv'), row.names = FALSE)
  saveRDS(results, file.path(output_dir, 'results.rds'))
  for (airport in evaluation_airports) {
    png(file.path(output_dir, 'plots', paste0(airport, '_forecasts.png')), width = 1400, height = 2000, res = 110)
    tryCatch(plot_joint_airport(results, airport), finally = dev.off())
  }
  print(results$comparison, row.names = FALSE)
  invisible(results)
}

if (sys.nframe() == 0L) {
  project_dir <- normalizePath(c('.', '..', '../..')[file.exists(file.path(c('.', '..', '../..'), 'data', 'weather_clean.rda'))][1L], winslash = '/')
  results <- run_joint_forward_selection(project_dir)
}

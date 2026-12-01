# Shared implementation for model_comparison.ipynb. Run from the project root, ModelFittingScratchWork/, or ModelFittingScratchWork/BEN/.
clean_file <- file.path(normalizePath(c('.', '..', '../..')[file.exists(file.path(c('.', '..', '../..'), 'data', 'weather_clean.rda'))][1L], winslash = '/'), 'data', 'weather_clean.rda')
load(clean_file)
dtw <- as.data.frame(weather_cleaned[weather_cleaned$airport == 'DTW', c('date', 'tmean', 'hum_mean', 'dew_mean')])
dtw <- dtw[order(dtw$date), ]
stopifnot(!anyDuplicated(dtw$date), all(diff(dtw$date) == 1))
lag_daily <- function(x, k) c(rep(NA_real_, k), head(x, -k))
for (k in 1:10) {
  dtw[[paste0('temp_lag', k)]] <- lag_daily(dtw$tmean, k)
  dtw[[paste0('humidity_lag', k)]] <- lag_daily(dtw$hum_mean / 100, k)
  dtw[[paste0('dew_lag', k)]] <- lag_daily(dtw$dew_mean, k)
  dtw[[paste0('temp_x_humidity_lag', k)]] <- dtw[[paste0('temp_lag', k)]] * dtw[[paste0('humidity_lag', k)]]
}
# Means strictly over t-10,...,t-1; missing days are not omitted from an average.
dtw$temp_avg10 <- rowMeans(dtw[, paste0('temp_lag', 1:10)])
dtw$humidity_avg10 <- rowMeans(dtw[, paste0('humidity_lag', 1:10)])
dtw$dew_avg10 <- rowMeans(dtw[, paste0('dew_lag', 1:10)])
days <- as.numeric(dtw$date - as.Date('2005-01-01'))
dtw$annual_sin <- sin(2*pi*days/365.25)
dtw$annual_cos <- cos(2*pi*days/365.25)
base_forward <- c(paste0('temp_lag', 1:10), paste0('humidity_lag', 1:10), paste0('temp_x_humidity_lag', 1:10))
base_average <- c('temp_lag1', 'temp_avg10', 'humidity_lag1', 'humidity_avg10')
all_predictors <- c(base_forward, paste0('dew_lag', 1:10), 'temp_avg10', 'humidity_avg10', 'dew_avg10', 'annual_sin', 'annual_cos')
ok <- complete.cases(dtw[, c('tmean', all_predictors)])
train <- dtw[dtw$date < as.Date('2013-01-01') & ok, ]
test <- dtw[dtw$date >= as.Date('2013-01-01') & dtw$date < as.Date('2015-01-01') & ok, ]
stopifnot(nrow(train) > length(all_predictors) + 1, nrow(test) > 1)
cat('Common training rows:', nrow(train), '; common held-out rows:', nrow(test), '\n')

helper_file <- file.path(normalizePath(c('.', '..', '../..')[file.exists(file.path(c('.', '..', '../..'), 'data', 'weather_clean.rda'))][1L], winslash = '/'), 'ModelFittingScratchWork', 'BEN', 'forward_selection_helpers.R')
source(helper_file)
score <- function(model, data) {
  predicted <- as.numeric(predict(model, newdata = data))
  errors <- data$tmean - predicted
  sst <- sum((data$tmean - mean(data$tmean))^2)
  persistence <- sum((data$tmean - data$temp_lag1)^2)
  c(MSE = mean(errors^2), R2 = 1-sum(errors^2)/sst,
    RMSE = sqrt(mean(errors^2)), MAE = mean(abs(errors)),
    skill_vs_persistence = 1-sum(errors^2)/persistence)
}
models <- list()
selection_paths <- list()
results <- list()
for (family in c('Forward10', 'Average10')) {
  for (dew in c(FALSE, TRUE)) {
    for (season in c(FALSE, TRUE)) {
      candidates <- if (family == 'Forward10') base_forward else base_average
      if (dew) candidates <- c(candidates, if (family == 'Forward10') paste0('dew_lag', 1:10) else c('dew_lag1', 'dew_avg10'))
      if (season) candidates <- c(candidates, 'annual_sin', 'annual_cos')
      id <- paste(family, if (dew) 'dew' else 'no_dew', if (season) 'season' else 'no_season', sep = '_')
      if (family == 'Forward10') {
        selection <- forward_aic(candidates, train)
        model <- selection$model
        selection_paths[[id]] <- selection$path
      } else model <- lm(reformulate(candidates, response = 'tmean'), data = train)
      models[[id]] <- model
      training <- score(model, train)
      testing <- score(model, test)
      results[[id]] <- data.frame(model = id, coefficients = model$rank, AIC = AIC(model),
        train_n = nrow(train), test_n = nrow(test),
        train_MSE = unname(training['MSE']), train_R2 = unname(training['R2']),
        test_MSE = unname(testing['MSE']), test_R2 = unname(testing['R2']),
        test_RMSE = unname(testing['RMSE']), test_MAE = unname(testing['MAE']),
        test_skill_vs_persistence = unname(testing['skill_vs_persistence']))
    }
  }
}
comparison <- do.call(rbind, results)
rownames(comparison) <- NULL
print(comparison, row.names = FALSE, digits = 7)
# Year-specific scores use the same model fitted/selected only through 2012.
by_year <- do.call(rbind, lapply(names(models), function(id) {
  do.call(rbind, lapply(c('2013', '2014'), function(year) {
    data <- test[format(test$date, '%Y') == year, ]
    values <- score(models[[id]], data)
    data.frame(model = id, year = year, n = nrow(data),
      MSE = unname(values['MSE']), R2 = unname(values['R2']),
      RMSE = unname(values['RMSE']), MAE = unname(values['MAE']))
  }))
}))
cat('\nHeld-out scores by year (trained on 2005-2012):\n')
print(by_year, row.names = FALSE)
best_id <- comparison$model[which.min(comparison$test_MSE)]
best_model <- models[[best_id]]
cat('\nBest combined 2013-2014 test MSE:', best_id, '\n')
cat(paste(deparse(formula(best_model)), collapse = ' '), '\n')
print(comparison[comparison$model == best_id, ], row.names = FALSE)
for (id in names(models)) {
  cat('\n===', id, '===\n')
  cat(paste(deparse(formula(models[[id]])), collapse = ' '), '\n')
  if (id %in% names(selection_paths)) print(selection_paths[[id]], row.names = FALSE)
  coefficient_stats <- coef(summary(models[[id]]))
  print(data.frame(term = rownames(coefficient_stats), coefficient_stats, row.names = NULL, check.names = FALSE), row.names = FALSE, max = 10000)
}

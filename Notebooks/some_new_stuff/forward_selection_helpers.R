# Shared by the single-airport and all-airport notebooks.
forward_base_candidates <- c(paste0('temp_lag', 1:10), paste0('humidity_lag', 1:10),
                             paste0('temp_x_humidity_lag', 1:10))
forward_all_candidates <- c(forward_base_candidates, paste0('dew_lag', 1:10),
                            'annual_sin', 'annual_cos')

make_forward_examples <- function(airport_data, h) {
  stopifnot(h %in% 1:5, nrow(airport_data) > 14L,
            !anyDuplicated(airport_data$date), all(diff(airport_data$date) == 1))
  lag_daily <- function(x, k) c(rep(NA_real_, k), head(x, -k))
  d <- data.frame(target_date = airport_data$date, origin_date = airport_data$date - h,
                  tmean = airport_data$tmean)
  for (k in 1:10) {
    offset <- h + k - 1L
    d[[paste0('temp_lag', k)]] <- lag_daily(airport_data$tmean, offset)
    d[[paste0('humidity_lag', k)]] <- lag_daily(airport_data$hum_mean / 100, offset)
    d[[paste0('dew_lag', k)]] <- lag_daily(airport_data$dew_mean, offset)
    d[[paste0('temp_x_humidity_lag', k)]] <- d[[paste0('temp_lag', k)]] * d[[paste0('humidity_lag', k)]]
    rows <- match(d$origin_date - (k - 1L), airport_data$date)
    stopifnot(isTRUE(all.equal(d[[paste0('temp_lag', k)]], airport_data$tmean[rows])),
              isTRUE(all.equal(d[[paste0('humidity_lag', k)]], airport_data$hum_mean[rows] / 100)),
              isTRUE(all.equal(d[[paste0('dew_lag', k)]], airport_data$dew_mean[rows])))
  }
  days <- as.numeric(d$target_date - as.Date('2005-01-01'))
  d$annual_sin <- sin(2*pi*days/365.25)
  d$annual_cos <- cos(2*pi*days/365.25)
  d
}

forward_aic <- function(candidates, data, forced_terms = character(), intercept = TRUE, additional_rank = 0L) {
  stopifnot(!anyDuplicated(c(candidates, forced_terms)),
            all(complete.cases(data[, c('tmean', candidates, forced_terms)])))
  fixed <- as.matrix(data[, forced_terms, drop = FALSE])
  if (intercept) fixed <- cbind('(Intercept)' = 1, fixed)
  stopifnot(ncol(fixed) > 0L, additional_rank >= 0L,
            nrow(data) > ncol(fixed) + additional_rank + length(candidates) + 1L)
  fixed_qr <- qr(fixed)
  stopifnot(fixed_qr$rank == ncol(fixed))
  optional <- as.matrix(data[, candidates, drop = FALSE])
  projected <- qr.resid(fixed_qr, cbind(response = data$tmean, optional))
  residual <- projected[, 1L]
  residual_x <- projected[, -1L, drop = FALSE]
  scales <- sqrt(colSums(residual_x^2))
  valid <- scales > sqrt(.Machine$double.eps) * pmax(1, sqrt(colSums(optional^2)))
  residual_x <- sweep(residual_x, 2L, ifelse(valid, scales, 1), '/')
  n <- nrow(data)
  parameter_count <- ncol(fixed) + additional_rank
  gaussian_aic <- function(rss, p) n * (log(2*pi) + 1 + log(rss/n)) + 2 * (p + 1)
  rss <- sum(residual^2)
  current_aic <- gaussian_aic(rss, parameter_count)
  path <- data.frame(step = 0L, term = '(forced baseline)', partial_p = NA_real_,
                     coefficients = parameter_count, AIC = current_aic, accepted = TRUE)
  selected <- character()
  remaining <- which(valid)
  for (step in seq_along(candidates)) {
    if (!length(remaining)) break
    x <- residual_x[, remaining, drop = FALSE]
    norm2 <- colSums(x^2)
    usable <- norm2 > 1e-12
    if (!any(usable)) break
    remaining <- remaining[usable]
    x <- x[, usable, drop = FALSE]
    norm2 <- norm2[usable]
    products <- as.vector(crossprod(x, residual))
    candidate_rss <- pmax(.Machine$double.xmin, rss - products^2/norm2)
    candidate_aic <- gaussian_aic(candidate_rss, parameter_count + 1L)
    best <- which.min(candidate_aic)
    index <- remaining[best]
    proposed_aic <- candidate_aic[best]
    f <- max(0, rss - candidate_rss[best]) / (candidate_rss[best] / (n - parameter_count - 1L))
    p <- pf(f, 1L, n - parameter_count - 1L, lower.tail = FALSE)
    accept <- is.finite(proposed_aic) && proposed_aic < current_aic
    path <- rbind(path, data.frame(step = step, term = candidates[index], partial_p = p,
      coefficients = parameter_count + 1L, AIC = proposed_aic, accepted = accept))
    if (!accept) break
    selected <- c(selected, candidates[index])
    parameter_count <- parameter_count + 1L
    q <- residual_x[, index] / sqrt(norm2[best])
    residual <- residual - q * sum(q * residual)
    residual_x <- residual_x - tcrossprod(q, as.vector(crossprod(q, residual_x)))
    residual_x <- residual_x - tcrossprod(q, as.vector(crossprod(q, residual_x)))
    rss <- sum(residual^2)
    current_aic <- gaussian_aic(rss, parameter_count)
    path$AIC[nrow(path)] <- current_aic
    remaining <- remaining[remaining != index]
  }
  terms <- c(forced_terms, selected)
  formula <- if (length(terms)) reformulate(terms, response = 'tmean', intercept = intercept) else tmean ~ 1
  model <- lm(formula, data = data)
  stopifnot(model$rank + additional_rank == parameter_count,
            abs(AIC(model) + 2 * additional_rank - current_aic) < 1e-6,
            all(forced_terms %in% names(coef(model))),
            all(diff(path$AIC[path$accepted]) < 0))
  environment(model$terms) <- baseenv()
  attr(model$model, 'terms') <- model$terms
  list(model = model, path = path, AIC = AIC(model) + 2 * additional_rank, criterion = 'AIC')
}

forward_score <- function(model, data) {
  predicted <- as.numeric(predict(model, newdata = data))
  error <- data$tmean - predicted
  sst <- sum((data$tmean - mean(data$tmean))^2)
  baseline <- sum((data$tmean - data$temp_lag1)^2)
  c(MSE = mean(error^2), R2 = if (sst > 0) 1 - sum(error^2)/sst else NA_real_,
    RMSE = sqrt(mean(error^2)), MAE = mean(abs(error)),
    skill_vs_persistence = if (baseline > 0) 1 - sum(error^2)/baseline else NA_real_,
    SSE = sum(error^2), SST = sst, persistence_SSE = baseline)
}

fit_forward_airport <- function(weather_cleaned, airport_code) {
  d <- as.data.frame(weather_cleaned[weather_cleaned$airport == airport_code,
                                     c('date', 'tmean', 'hum_mean', 'dew_mean')])
  d <- d[order(d$date), ]
  examples <- setNames(lapply(1:5, function(h) make_forward_examples(d, h)), as.character(1:5))
  test_dates <- Reduce(intersect, lapply(examples, function(x) {
    as.character(x$target_date[x$target_date >= as.Date('2013-01-01') &
      x$target_date < as.Date('2015-01-01') & complete.cases(x[, c('tmean', forward_all_candidates)])])
  }))
  stopifnot(length(test_dates) > 1L)
  models <- paths <- evaluations <- results <- annual <- coefficients <- formulas <- list()
  coverage <- list()
  for (h in 1:5) {
    x <- examples[[as.character(h)]]
    test <- x[as.character(x$target_date) %in% test_dates, ]
    # Parameters must be estimable at even the earliest test origin. For h=5
    # targeting Jan 1, 2013 this excludes training targets after Dec 27, 2012.
    train_end <- min(as.Date('2012-12-31'), min(test$origin_date))
    train <- x[x$target_date <= train_end & complete.cases(x[, c('tmean', forward_all_candidates)]), ]
    stopifnot(nrow(train) > length(forward_all_candidates) + 1L,
              all(train$target_date < as.Date('2013-01-01')),
              all(test$origin_date == test$target_date - h),
              max(train$target_date) <= min(test$origin_date))
    coverage[[as.character(h)]] <- data.frame(airport = airport_code, horizon = h,
      train_n = nrow(train), test_n = nrow(test), train_end = as.character(max(train$target_date)),
      test_days_excluded = sum(x$target_date >= as.Date('2013-01-01') & x$target_date < as.Date('2015-01-01')) - nrow(test))
    for (dew in c(FALSE, TRUE)) {
      for (season in c(FALSE, TRUE)) {
        candidates <- forward_base_candidates
        if (dew) candidates <- c(candidates, paste0('dew_lag', 1:10))
        if (season) candidates <- c(candidates, 'annual_sin', 'annual_cos')
        variant <- paste(if (dew) 'dew' else 'no_dew', if (season) 'season' else 'no_season', sep = '_')
        id <- paste0('h', h, '_', variant)
        selection <- forward_aic(candidates, train)
        model <- selection$model
        models[[id]] <- model
        paths[[id]] <- selection$path
        training <- forward_score(model, train)
        testing <- forward_score(model, test)
        results[[id]] <- data.frame(airport = airport_code, id = id, horizon = h, variant = variant,
          coefficients = model$rank, train_n = nrow(train), test_n = nrow(test),
          train_end = as.character(max(train$target_date)), criterion = 'AIC', AIC = selection$AIC,
          train_MSE = unname(training['MSE']), train_R2 = unname(training['R2']),
          test_MSE = unname(testing['MSE']), test_R2 = unname(testing['R2']),
          test_RMSE = unname(testing['RMSE']), test_MAE = unname(testing['MAE']),
          test_skill_vs_persistence = unname(testing['skill_vs_persistence']),
          test_SSE = unname(testing['SSE']), test_SST = unname(testing['SST']),
          persistence_SSE = unname(testing['persistence_SSE']))
        evaluations[[id]] <- data.frame(airport = airport_code, id = id, horizon = h, variant = variant,
          origin_date = test$origin_date, target_date = test$target_date,
          actual = test$tmean, persistence = test$temp_lag1,
          predicted = as.numeric(predict(model, newdata = test)))
        values <- coef(summary(model))
        coefficients[[id]] <- data.frame(airport = airport_code, id = id, horizon = h, variant = variant,
          term = rownames(values), estimate = values[, 1], standard_error = values[, 2],
          t_statistic = values[, 3], p_value = values[, 4], row.names = NULL)
        formulas[[id]] <- data.frame(airport = airport_code, id = id,
          formula = paste(deparse(formula(model)), collapse = ' '), AIC = selection$AIC)
        for (year in c('2013', '2014')) {
          year_data <- test[format(test$target_date, '%Y') == year, ]
          values <- forward_score(model, year_data)
          annual[[paste(id, year)]] <- data.frame(airport = airport_code, id = id, horizon = h,
            variant = variant, year = year, n = nrow(year_data),
            MSE = unname(values['MSE']), R2 = unname(values['R2']),
            RMSE = unname(values['RMSE']), MAE = unname(values['MAE']))
        }
      }
    }
  }
  bind <- function(x) { out <- do.call(rbind, x); rownames(out) <- NULL; out }
  comparison <- bind(results)
  best_by_horizon <- bind(lapply(1:5, function(h) {
    rows <- comparison[comparison$horizon == h, ]
    rows[which.min(rows$test_MSE), ]
  }))
  list(airport = airport_code, models_by_horizon = models, selection_paths = paths,
    evaluations = evaluations, comparison = comparison, by_year = bind(annual),
    best_by_horizon = best_by_horizon, coefficients = bind(coefficients),
    formulas = bind(formulas), coverage = bind(coverage), test_dates = test_dates)
}

plot_forward_airport <- function(result) {
  old <- par(mfrow = c(5, 1), mar = c(3, 4, 3, 1))
  on.exit(par(old))
  for (id in result$best_by_horizon$id) {
    x <- result$evaluations[[id]]
    plot(x$target_date, x$actual, pch = 16, cex = 0.3,
      ylim = range(c(x$actual, x$predicted)), xlab = 'Target date (2013-2014)',
      ylab = 'Mean temperature (F)', main = paste(result$airport, id))
    points(x$target_date, x$predicted, col = 'steelblue', pch = 3, cex = 0.35)
    legend('topleft', c('Actual', 'Direct forecast'), col = c('black', 'steelblue'),
      pch = c(16, 3), bty = 'n', cex = 0.75)
  }
}

# Building blocks shared by the departure-LASSO notebooks, taken from LassoDepartureModel.ipynb (Sections 1-2). With
# their defaults (leading = FALSE, fill_mean = FALSE) fill_window and window_features are unchanged from that notebook;
# the options implement FULLNET_IMPUTE=1 of full_network_pipeline.R. Source this file after defining the settings the
# functions read from the calling environment:
#   window_days  (15)    length of the observed window
#   max_fill     (3)     longest gap, in days, filled inside a window
#   n_harmonics  (2)     annual sine/cosine pairs in the climatology
#   n_lambda     (16)    length of the LASSO path
# Requires tidyverse (lubridate, tibble, purrr) and glmnet to be attached.

# Carry the last observed value forward across gaps of up to max_gap days, inside each window.
# W has one row per window and one column per day of the window; nothing outside the window is used.
# leading = TRUE also fills a gap at the START of the window (up to max_gap days, nothing earlier to carry) backward
# from the window's first observed value; the default FALSE leaves it missing, as in LassoDepartureModel.ipynb.
fill_window <- function(W, max_gap = max_fill, leading = FALSE) {
  if (leading) {
    first <- max.col(!is.na(W), ties.method = "first")      # first observed day (1 when the row is all missing)
    for (j in seq_len(max_gap)) {
      rows <- which(first > j & first <= max_gap + 1)
      if (length(rows) > 0) W[cbind(rows, j)] <- W[cbind(rows, first[rows])]
    }
  }
  age <- ifelse(is.na(W[, 1]), NA_real_, 0)               # days since the last observed value
  for (j in seq_len(ncol(W))[-1]) {
    observed <- !is.na(W[, j])
    carry    <- !observed & !is.na(age) & age < max_gap
    W[carry, j] <- W[carry, j - 1]
    age <- ifelse(observed, 0, ifelse(carry, age + 1, NA_real_))
  }
  W
}

# Annual sine/cosine terms of a vector of dates
harmonics <- function(date) {
  w <- 2 * pi * yday(date) / 365.25
  out <- list()
  for (k in seq_len(n_harmonics)) {
    out[[paste0("sin", k)]] <- sin(k * w)
    out[[paste0("cos", k)]] <- cos(k * w)
  }
  as_tibble(out)
}
season_basis <- function(date) cbind(intercept = 1, as.matrix(harmonics(date)))

# Window features for every origin with a full window (d: one airport's consecutive days, a column per variable).
# leading:   passed to fill_window (fill a short gap at the start of the window).
# fill_mean: a day still missing after gap filling no longer makes a feature missing. A k-day mean averages the
#            observed days among its k; a lag, or a mean with no observed day, takes the mean of the window's observed
#            days. A feature stays NA only when the whole window is missing. A complete window gives the same features
#            either way.
window_features <- function(d, vars, leading = FALSE, fill_mean = FALSE) {
  obs_mean <- function(M) { m <- rowMeans(M, na.rm = TRUE); m[is.nan(m)] <- NA; m }
  out <- list()
  for (v in vars) {
    # embed(): row i holds days i+14, i+13, ..., i; reversed, its columns are days 1-15 of the window ending at i+14
    W <- fill_window(embed(d[[v]], window_days)[, window_days:1, drop = FALSE], leading = leading)
    if (fill_mean) {
      wmean <- obs_mean(W)
      lag   <- \(j) coalesce(W[, j], wmean)
      avg   <- \(k) coalesce(obs_mean(W[, (window_days - k + 1):window_days, drop = FALSE]), wmean)
    } else {
      lag   <- \(j) W[, j]
      avg   <- \(k) rowMeans(W[, (window_days - k + 1):window_days, drop = FALSE])
    }
    out[[paste0(v, "_l0")]]    <- lag(window_days)
    out[[paste0(v, "_l1")]]    <- lag(window_days - 1)
    out[[paste0(v, "_l2")]]    <- lag(window_days - 2)
    out[[paste0(v, "_avg5")]]  <- avg(5)
    out[[paste0(v, "_avg10")]] <- avg(10)
    out[[paste0(v, "_avg15")]] <- avg(15)
  }
  as_tibble(out)
}

# Seasonal normal of every variable: least squares on the harmonic basis, using the days outside the excluded years.
# Returns the coefficients, one column per variable.
fit_normals <- function(d, vars, excl = integer(0)) {
  B    <- season_basis(d$date)
  keep <- !(year(d$date) %in% excl)
  sapply(vars, function(v) {
    ok <- keep & !is.na(d[[v]])
    qr.coef(qr(B[ok, , drop = FALSE]), d[[v]][ok])
  })
}
normal_at  <- function(date, coefs) season_basis(date) %*% coefs
departures <- function(d, coefs) as_tibble(as.matrix(d[colnames(coefs)]) - normal_at(d$date, coefs))

# Origins whose span (window start to the last forecast day) avoids the excluded years
span_ok <- function(base, excl) !(base$first_year %in% excl | base$year %in% excl | base$last_year %in% excl)

# glmnet can stop a path early; repeat its last fit so every path has n_lambda positions
pad <- function(x) c(x, rep(tail(x, 1), n_lambda - length(x)))
path_predict <- function(fit, X) {
  P <- predict(fit, X)
  if (ncol(P) < n_lambda) P <- cbind(P, P[, rep(ncol(P), n_lambda - ncol(P)), drop = FALSE])
  P
}

# Pooled lambda choice: held-out year y gets the grid position minimising the SSE summed over the OTHER held-out years
pick_other_years <- function(sse, test_year) map_int(test_year, \(y) which.min(reduce(sse[test_year != y], `+`)))

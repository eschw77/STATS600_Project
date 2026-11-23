fit_grouped_joint_aic <- function(data, candidates, selector = forward_aic) {
  stopifnot(all(complete.cases(data[, c('tmean', 'airport', 'annual_sin', 'annual_cos', candidates)])))
  airports <- sort(unique(as.character(data$airport)))
  groups <- split(seq_len(nrow(data)), factor(data$airport, levels = airports))
  x <- as.matrix(data[, candidates, drop = FALSE])
  forced <- cbind(intercept = 1, annual_sin = data$annual_sin, annual_cos = data$annual_cos)
  y_residual <- numeric(nrow(data))
  x_residual <- matrix(0, nrow(data), length(candidates), dimnames = list(NULL, candidates))
  group_qr <- vector('list', length(airports))
  names(group_qr) <- airports
  for (airport in airports) {
    rows <- groups[[airport]]
    decomposition <- qr(forced[rows, , drop = FALSE])
    stopifnot(decomposition$rank == 3L)
    group_qr[[airport]] <- decomposition
    residuals <- qr.resid(decomposition, cbind(data$tmean[rows], x[rows, , drop = FALSE]))
    y_residual[rows] <- residuals[, 1L]
    x_residual[rows, ] <- residuals[, -1L, drop = FALSE]
  }
  forced_rank <- 3L * length(airports)
  projected <- as.data.frame(x_residual)
  projected$tmean <- y_residual
  selection <- selector(candidates, projected, additional_rank = forced_rank - 1L)
  selected <- setdiff(names(coef(selection$model)), '(Intercept)')
  k <- length(selected)
  if (k) {
    shared_fit <- lm.fit(x_residual[, selected, drop = FALSE], y_residual)
    stopifnot(shared_fit$rank == k)
    beta <- setNames(as.numeric(shared_fit$coefficients), selected)
    residual <- as.numeric(shared_fit$residuals)
    shared_inverse <- chol2inv(qr.R(shared_fit$qr))
    order <- shared_fit$qr$pivot
    shared_inverse[order, order] <- shared_inverse
  } else {
    beta <- numeric()
    residual <- y_residual
    shared_inverse <- matrix(numeric(), 0, 0)
  }
  n <- nrow(data)
  p <- forced_rank + k
  rss <- sum(residual^2)
  sigma2 <- rss / (n - p)
  baseline <- matrix(NA_real_, nrow = length(airports), ncol = 3L,
    dimnames = list(airports, colnames(forced)))
  baseline_se <- baseline
  for (airport in airports) {
    rows <- groups[[airport]]
    f <- forced[rows, , drop = FALSE]
    adjustment <- if (k) as.vector(x[rows, selected, drop = FALSE] %*% beta) else rep(0, length(rows))
    baseline[airport, ] <- qr.coef(group_qr[[airport]], data$tmean[rows] - adjustment)
    inverse <- chol2inv(qr.R(group_qr[[airport]]))
    pivot <- group_qr[[airport]]$pivot
    inverse[pivot, pivot] <- inverse
    variance <- sigma2 * inverse
    if (k) {
      g <- qr.coef(group_qr[[airport]], x[rows, selected, drop = FALSE])
      variance <- variance + sigma2 * g %*% shared_inverse %*% t(g)
    }
    baseline_se[airport, ] <- sqrt(diag(variance))
  }
  forced_terms <- c(paste0('airport_', airports), paste0('sin_', airports), paste0('cos_', airports))
  coefficients <- setNames(c(baseline[, 1], baseline[, 2], baseline[, 3], beta), c(forced_terms, selected))
  standard_errors <- c(baseline_se[, 1], baseline_se[, 2], baseline_se[, 3],
                        if (k) sqrt(sigma2 * diag(shared_inverse)) else numeric())
  t_values <- coefficients / standard_errors
  coefficient_table <- cbind(Estimate = coefficients, 'Std. Error' = standard_errors,
    't value' = t_values, 'Pr(>|t|)' = 2*pt(abs(t_values), n-p, lower.tail = FALSE))
  aic <- n * (log(2*pi) + 1 + log(rss/n)) + 2*(p+1L)
  stopifnot(abs(aic - selection$AIC) < 1e-5)
  model <- structure(list(coefficients = coefficients, baseline = baseline, shared_coefficients = beta,
    coefficient_table = coefficient_table, airports = airports, forced_terms = forced_terms,
    selected = selected, rank = p, forced_rank = forced_rank, n = n, rss = rss,
    df.residual = n-p, sigma = sqrt(sigma2), aic = aic,
    r.squared = 1-rss/sum((data$tmean-mean(data$tmean))^2),
    formula = reformulate(c(forced_terms, selected), response = 'tmean', intercept = FALSE)),
    class = 'joint_airport_model')
  environment(model$formula) <- baseenv()
  stopifnot(abs(sum((data$tmean-predict(model, data))^2)-rss) < 1e-5)
  list(model = model, path = selection$path, AIC = aic, criterion = 'AIC')
}

predict.joint_airport_model <- function(object, newdata, ...) {
  rows <- match(as.character(newdata$airport), rownames(object$baseline))
  if (anyNA(rows)) stop('Prediction airport was not present in training.')
  baseline <- object$baseline[rows, , drop = FALSE]
  predicted <- baseline[, 1] + baseline[, 2]*newdata$annual_sin + baseline[, 3]*newdata$annual_cos
  if (length(object$selected)) predicted <- predicted +
    as.vector(as.matrix(newdata[, object$selected, drop = FALSE]) %*% object$shared_coefficients)
  as.numeric(predicted)
}

coef.joint_airport_model <- function(object, ...) object$coefficients
formula.joint_airport_model <- function(x, ...) x$formula
AIC.joint_airport_model <- function(object, ..., k = 2) {
  if (k != 2) stop('This model uses AIC with k = 2.')
  object$aic
}
summary.joint_airport_model <- function(object, ...) {
  structure(list(coefficients = object$coefficient_table, sigma = object$sigma,
    df = c(object$rank, object$df.residual), r.squared = object$r.squared,
    n = object$n, airports = length(object$airports), AIC = object$aic), class = 'summary.joint_airport_model')
}
print.summary.joint_airport_model <- function(x, ...) {
  cat('Joint airport regression:', x$airports, 'training airports;', x$n, 'training rows\n')
  printCoefmat(x$coefficients)
  cat('Residual standard error:', x$sigma, '; residual df:', x$df[2], '\nTraining R-squared:', x$r.squared, '\nAIC:', x$AIC, '\n')
  invisible(x)
}

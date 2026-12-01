# Paired comparison of network_forward_EBIC against the non-Ben models whose
# per-forecast predictions are saved (no model is refitted). Forecasts are matched
# on target x airport x lead x origin date, so every model is scored on identical
# forecasts. Every target present in the network predictions (tmax/tmean/tmin) is used.
#   Rscript --vanilla ModelFittingScratchWork/BEN/compare_external_models.R [rstyle|loyo]   (from project root)

compare_external <- function(protocol = c('rstyle', 'loyo'), project_dir = '.') {
  protocol <- match.arg(protocol)
  out <- file.path(project_dir, 'outputs')
  new <- read.csv(file.path(out, 'network_forward_selection', protocol, 'predictions.csv'))
  if (!'target' %in% names(new)) new$target <- 'tmean'
  new <- data.frame(target = as.character(new$target), airport = new$airport, h = new$horizon,
    origin = as.Date(new$origin_date), actual = new$actual, new_pred = new$predicted)
  sources <- if (protocol == 'rstyle') {
    c(file.path(out, 'model_fitting', 'lasso_models.rds'),
      file.path(out, 'model_fitting', 'harmonic_window_models.rds'))
  } else file.path(out, 'lasso_model', 'loyo_monthly_predictions.rds')
  base <- do.call(rbind, lapply(sources, function(f) {
    p <- readRDS(f)$preds
    p <- p[as.character(p$target) %in% unique(new$target) & p$airport %in% unique(new$airport), ]
    data.frame(model = as.character(p$model), target = as.character(p$target),
      airport = p$airport, h = p$h, origin = as.Date(p$origin), base_actual = p$actual,
      base_pred = p$pred, source = basename(dirname(f)))
  }))
  rows <- lapply(split(base, base$model), function(b) {
    m <- merge(new, b, by = c('target', 'airport', 'h', 'origin'))
    stopifnot(nrow(m) > 0, max(abs(m$actual - m$base_actual)) < 1e-6)
    do.call(rbind, lapply(split(m, list(m$target, m$h), drop = TRUE), function(d) {
      e_new <- (d$actual - d$new_pred)^2; e_base <- (d$actual - d$base_pred)^2
      month <- format(d$origin, '%Y-%m')
      md <- tapply(e_new - e_base, month, mean)   # month-clustered SE of the difference
      won <- tapply(e_new, d$airport, mean) < tapply(e_base, d$airport, mean)
      data.frame(model = d$model[1], source = d$source[1], target = d$target[1],
        horizon = d$h[1], forecast_day = 15L + d$h[1], paired_n = nrow(d),
        EBIC_MSE = mean(e_new), baseline_MSE = mean(e_base),
        delta_MSE = mean(e_new - e_base), delta_SE = sd(md) / sqrt(length(md)),
        airports_won = sum(won), airports = length(won))
    }))
  })
  res <- do.call(rbind, rows)
  res <- res[order(res$target, res$horizon, res$baseline_MSE), ]
  file <- file.path(out, 'network_forward_selection', protocol, 'external_paired_comparison.csv')
  write.csv(res, file, row.names = FALSE)
  print(res, row.names = FALSE, digits = 3)
  cat('Written to', file, '\n')
  invisible(res)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  compare_external(if (length(args)) args[1] else 'rstyle')
}

# Shared implementation for all_airports_forward_selection.ipynb.
fit_and_save_forward_airport <- function(airport, project_dir, verbose = TRUE) {
  code <- new.env(parent = globalenv())
  sys.source(file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'forward_selection_helpers.R'), envir = code)
  data_env <- new.env()
  load(file.path(project_dir, 'data', 'weather_clean.rda'), envir = data_env)
  output_dir <- file.path(project_dir, 'outputs', 'all_airports_forward_selection')
  if (verbose) cat('Fitting', airport, '(5 horizons x 4 variants)...\n')
  result <- code$fit_forward_airport(data_env$weather_cleaned, airport)
  saveRDS(result, file.path(output_dir, 'models', paste0(airport, '.rds')))
  png(file.path(output_dir, 'plots', paste0(airport, '_forecasts.png')),
      width = 1400, height = 2000, res = 110)
  tryCatch(code$plot_forward_airport(result), finally = dev.off())
  path_rows <- lapply(names(result$selection_paths), function(id) {
    data.frame(airport = airport, id = id, result$selection_paths[[id]])
  })
  write.csv(do.call(rbind, path_rows), file.path(output_dir, paste0(airport, '_selection_paths.csv')), row.names = FALSE)
  if (verbose) cat('Finished', airport, ':', result$coverage$test_n[1], 'common test days.\n')
  result[c('airport', 'comparison', 'by_year', 'best_by_horizon', 'coefficients', 'formulas', 'coverage')]
}

run_all_airports_forward <- function(project_dir = '.', verbose = TRUE, refit = TRUE) {
  project_dir <- normalizePath(project_dir, winslash = '/', mustWork = TRUE)
  code <- new.env(parent = globalenv())
  sys.source(file.path(project_dir, 'ModelFittingScratchWork', 'BEN', 'forward_selection_helpers.R'), envir = code)
  data_env <- new.env()
  load(file.path(project_dir, 'data', 'weather_clean.rda'), envir = data_env)
  airports <- c('ABQ', 'ATL', 'BOS', 'DEN', 'DFW', 'DLH', 'DTW', 'EYW',
                'IAD', 'LAN', 'LAX', 'SEA', 'SFO', 'SLC', 'TVC')
  stopifnot(all(airports %in% data_env$weather_cleaned$airport))
  output_dir <- file.path(project_dir, 'outputs', 'all_airports_forward_selection')
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(output_dir, 'models'), showWarnings = FALSE)
  dir.create(file.path(output_dir, 'plots'), showWarnings = FALSE)
  if (refit) {
    results <- lapply(airports, fit_and_save_forward_airport, project_dir = project_dir, verbose = verbose)
  } else {
    results <- lapply(airports, function(airport) {
      result <- readRDS(file.path(output_dir, 'models', paste0(airport, '.rds')))
      stopifnot('train_end' %in% names(result$coverage), all(result$comparison$criterion == 'AIC'),
                'criterion' %in% names(result$comparison))
      result[c('airport', 'comparison', 'by_year', 'best_by_horizon',
               'coefficients', 'formulas', 'coverage')]
    })
  }
  names(results) <- airports
  bind <- function(field) {
    out <- do.call(rbind, lapply(results, function(x) x[[field]]))
    rownames(out) <- NULL
    out
  }
  comparison <- bind('comparison')
  by_year <- bind('by_year')
  best_by_airport_horizon <- bind('best_by_horizon')
  coefficients <- bind('coefficients')
  formulas <- bind('formulas')
  coverage <- bind('coverage')
  stopifnot(nrow(comparison) == 300L, nrow(best_by_airport_horizon) == 75L,
            nrow(by_year) == 600L, all(is.finite(comparison$test_MSE)))
  pooled <- do.call(rbind, lapply(1:5, function(h) {
    do.call(rbind, lapply(unique(comparison$variant), function(variant) {
      rows <- comparison[comparison$horizon == h & comparison$variant == variant, ]
      data.frame(horizon = h, variant = variant, airports = nrow(rows), test_n = sum(rows$test_n),
        test_MSE = sum(rows$test_SSE)/sum(rows$test_n),
        test_RMSE = sqrt(sum(rows$test_SSE)/sum(rows$test_n)),
        test_R2_within_airport = 1 - sum(rows$test_SSE)/sum(rows$test_SST),
        skill_vs_persistence = 1 - sum(rows$test_SSE)/sum(rows$persistence_SSE))
    }))
  }))
  # Weighted pooled R2 removes each airport's own test mean; climate differences
  # between airports do not artificially inflate the explained variance.
  mse_wide <- data.frame(airport = airports)
  r2_wide <- data.frame(airport = airports)
  for (h in 1:5) {
    rows <- best_by_airport_horizon[best_by_airport_horizon$horizon == h, ]
    mse_wide[[paste0('h', h)]] <- rows$test_MSE[match(airports, rows$airport)]
    r2_wide[[paste0('h', h)]] <- rows$test_R2[match(airports, rows$airport)]
  }
  tables <- list(all_model_scores = comparison, by_year = by_year,
    best_by_airport_horizon = best_by_airport_horizon,
    best_test_MSE_by_airport = mse_wide, best_test_R2_by_airport = r2_wide,
    pooled_by_variant_horizon = pooled, coefficients = coefficients,
    model_formulas = formulas, data_coverage = coverage)
  for (name in names(tables)) {
    write.csv(tables[[name]], file.path(output_dir, paste0(name, '.csv')), row.names = FALSE)
  }
  results <- c(tables, list(output_dir = output_dir))
  saveRDS(results, file.path(output_dir, 'summary.rds'))
  cat('\nBest observed test MSE by airport and horizon:\n')
  print(mse_wide, row.names = FALSE, digits = 5)
  cat('\nBest observed test R2 by airport and horizon:\n')
  print(r2_wide, row.names = FALSE, digits = 5)
  cat('\nAll results saved to:', output_dir, '\n')
  invisible(results)
}

if (sys.nframe() == 0L) {
  project_dir <- normalizePath(c('.', '..', '../..')[file.exists(file.path(c('.', '..', '../..'), 'data', 'weather_clean.rda'))][1L], winslash = '/')
  results <- run_all_airports_forward(project_dir)
}

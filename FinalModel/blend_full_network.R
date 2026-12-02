# LASSO shrinkage layer on top of the cached full-network LOYO forecasts.
#
# The base pipeline already produces a good forecast for every "cell" i = (month m, horizon h, airport a, target t):
# a LOYO forecast Xhat_{i,y} and the observed value Y_{i,y} for each of 10 years y (2005..2014). Over the 15 target
# airports that is 12*5*15*3 = 2700 cells. Those forecasts are near unbiased, so there is little bias left to remove;
# what remains is VARIANCE. This layer is a shrinkage estimator in the James-Stein spirit: pull each longer-lead
# forecast toward a lower-variance anchor, trading a little bias for a larger variance reduction, and let a LASSO
# penalty choose how far to pull. The anchor is the DAY-16 forecast (horizon 1) of the same airport+target+month --
# the sharpest, lowest-variance forecast in the month -- and the longer leads (days 17..20) are shrunk toward it.
#
# The model, per forecast day d in {17..20}, fit to the departure r_i = Y_i - Xhat_{i,16} from the anchor:
#
#     Yhat_i = Xhat_{i,16} + gamma_d*(Xhat_i - Xhat_{i,16}) + sum_k beta_{d,k}*(feature_{i,k} - Xhat_{i,16})
#
# All predictors are measured as departures from the day-16 anchor and there is NO free intercept (a fitted bias only
# added variance on days where no correction helped). The features stay WITHIN THE MONTH -- the own forecast, the
# same airport+target's other four horizons, and the same cell's other two targets -- so every term is leakage-safe
# by construction (no cross-month borrowing). Each slope, including the own coefficient gamma (self-shrinkage), is
# penalized: as lambda grows every slope -> 0 and the forecast collapses to the day-16 anchor. Day 16 itself is a
# pass-through (no correction), so it is never worse than the base forecast.
#
# Variance reduction by POOLING: fitting one correction per cell from 9 years overfits (estimation variance swamps
# the signal -- the per-cell version was far worse than the base forecast). Instead the coefficients are SHARED
# across all cells of a group and estimated jointly on thousands of (cell, year) rows. Two groupings are reported:
# "target" (3 groups) and "target_day" (15 groups). Each day gets its own shrinkage strength via a per-day penalty
# multiplier (coordinate descent on the inner-LOYO SSE), with lambda co-selected.
#
# Leakage mask / penalize-then-zero: the design can also carry future-month "leak" features; they are given a huge
# penalty.factor and hard-zeroed after the fit. With the within-month feature set there are no such features, so
# is_leak is empty and the hard-zero step is a no-op kept for shape.
#
# Honest evaluation (outer LOYO over the shrinkage layer): for each held-out year y*, the coefficients are fit on the
# OTHER 9 years, lambda and the per-day multipliers chosen by an inner LOYO over those 9, then applied to y*. Scored
# over 10 held-out years, days 16..20, 15 target airports, per target. The cached base forecasts already held out
# year y, so using them is only a slight barrier break; this layer adds NO further leak.
#
# Run from the project root (so renv activates):  Rscript FinalModel/blend_full_network.R

suppressPackageStartupMessages({
  library(tidyverse)
  library(glmnet)
})

# Source of the cached base forecasts and where to write; override with BLEND_BASE / BLEND_OUT.
# Default is the complete-case full-network cache; set BLEND_BASE=outputs/lasso_full_network_98_imputed to use the
# imputed cache (and point BLEND_OUT at a separate directory so the two runs do not overwrite each other).
base_dir  <- Sys.getenv("BLEND_BASE", "outputs/lasso_full_network_98")
out_dir   <- Sys.getenv("BLEND_OUT",  "outputs/blend_full_network")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
message("base: ", base_dir, "  ->  out: ", out_dir)

target_airports <- c("ABQ","ATL","BOS","DEN","DFW","DLH","DTW","EYW","IAD","LAN","LAX","SEA","SFO","SLC","TVC")
targets   <- c("tmax","tmean","tmin")
horizons  <- 1:5
years     <- 2005:2014
lambda_grid <- 10^seq(3, -3, length.out = 55)   # inner-CV grid for the shrinkage lambda (temperature scale); wide so
                                                # the pooled choice is not clipped (max lambda -> full shrink to anchor)

lambda_cols <- sprintf("p%02d", 1:16)

# ---- Load: the base-model forecast at its chosen lambda, plus the observed value, for each cell x year ----------
# Which base estimator to shrink: "full" (126 per source, default) or "net5" (5 per source). Override with BLEND_MODEL.
base_model <- Sys.getenv("BLEND_MODEL", "full")
message("base model: ", base_model)
loyo_types <- cols(airport = "c", model = "c", target = "c", h = "i", test_year = "i", origin = "D", .default = "d")
choice <- read_csv(file.path(base_dir, "lambda_choice.csv"),
                   col_types = cols(.default = "c", i_loyo = "i", i_final = "i")) |>
  filter(model == base_model) |>
  distinct(target, h, i_final)                        # base lambda position is pooled per (target,h), constant over years

# the pNN column holding the base model's deployed forecast for a (target,h)
pick_col <- function(tg, hh) lambda_cols[choice$i_final[choice$target == tg & choice$h == as.integer(hh)]]

load_airport <- function(ap) {
  d <- read_csv(file.path(base_dir, "loyo", paste0(ap, ".csv")), col_types = loyo_types) |>
    filter(model == base_model, target %in% targets, h %in% horizons, test_year %in% years)
  d |>
    mutate(month = month(origin),
           fcol  = map2_chr(target, h, pick_col),
           fcst  = map2_dbl(seq_len(n()), fcol, \(r, c) d[[c]][r])) |>
    transmute(airport = ap, target, h, month, year = test_year, actual, fcst)
}
message("loading ", length(target_airports), " airports ...")
long <- list_rbind(map(target_airports, load_airport))

# cell id and ordering
long <- long |>
  mutate(cell = paste(month, h, airport, target, sep = "|")) |>
  arrange(cell, year)
cells <- long |> distinct(cell, month, h, airport, target) |> arrange(month, h, airport, target)
stopifnot(nrow(cells) == 12 * length(horizons) * length(target_airports) * length(targets))   # 2700
K <- nrow(cells)
message("cells: ", K)

# forecast matrix F (cell x year) and observed matrix O (cell x year), columns = years
to_wide <- function(col) {
  m <- long |> select(cell, year, !!col := all_of(col)) |>
    pivot_wider(names_from = year, values_from = !!col) |>
    arrange(match(cell, cells$cell))
  stopifnot(identical(m$cell, cells$cell))
  as.matrix(m[as.character(years)])
}
Fmat <- to_wide("fcst")     # K x 10 forecasts (some NA: base model skipped that cell x year fold)
Omat <- to_wide("actual")   # K x 10 observed  (NA in the same places)
stopifnot(identical(is.na(Fmat), is.na(Omat)), ncol(Fmat) == length(years))
message("cell x year cells with a forecast: ", sum(!is.na(Fmat)), " / ", length(Fmat),
        " (", sum(rowSums(is.na(Fmat)) > 0), " cells have a gap)")

# ---- Pooled-parameter blend: shared correction coefficients, estimated across many cells ------------------------
# The per-cell version failed because each cell's correction was estimated from only 9 years, so the estimation
# variance swamped any signal (even a per-cell bias made MSE worse). Here we POOL the coefficients across cells of a
# group and estimate them jointly on ~2700/|groups| x 9 rows. The own coefficient is anchored at 1 via gamma=1+delta
# (equivalently, we regress the residual r = Y - Xhat and put the own forecast in as a penalized column, so LASSO
# shrinks gamma toward 1, not 0). Every correction feature is a RELATIVE-STRUCTURE forecast whose meaning is the same
# for every cell, so a single shared coefficient is well defined and leakage-safe (month <= m):
#
#   own          the cell's own full-model forecast Xhat_i                              (-> gamma = 1 + delta)
#   mlag1..3     same airport+target+horizon, 1/2/3 MONTHS earlier (strictly past)
#   oh1..4       same airport+target+MONTH, the other four horizons' forecasts
#   ot1..2       same airport+month+horizon, the other two targets' forecasts
#
# Model, for a cell i in group g, fit to the residual r_i = Y_i - Xhat_i:
#   r_i = a0_g + delta_g*own_i + sum_k beta_{g,k} feature_{i,k}   =>   Yhat_i = Xhat_i + (that linear predictor)
# a0_g (group bias) is unpenalized; delta_g and the beta_{g,k} are penalized (shrink the correction to zero -> own
# forecast + group bias is the floor). A missing feature (e.g. January has no month-lag) is set to 0, so with any
# coefficient it contributes nothing. lambda is pooled WITHIN the group via inner LOYO over the training years.
#
# Groupings compared: "target" (3 groups, maximal pooling) and "target_day" (15 groups, lets the correction grow
# with lead time). Both are fit in one run and scored against the own-forecast baseline.

cell_month   <- cells$month
cell_airport <- cells$airport
cell_target  <- cells$target
cell_h       <- cells$h

# Index lookup: cell with a given (airport, target, month, h), or NA if absent.
cell_key  <- paste(cells$airport, cells$target, cells$month, cells$h, sep = "|")
key_index <- setNames(seq_len(K), cell_key)
find_cell <- function(ap, tg, mo, hh) {
  idx <- key_index[paste(ap, tg, mo, hh, sep = "|")]
  if (is.na(idx)) NA_integer_ else unname(idx)
}

# For each cell, the source-cell index of each feature (NA = feature absent -> zero-filled). WITHIN ONE MONTH ONLY:
# the features are the own forecast, the same airport+target's other four horizons, and the same cell's other two
# targets -- all in the SAME month, so every feature is leakage-safe by construction (no month-lag, no month-lead).
# With no cross-month terms there are no future-month leakers, so the penalize-then-zero machinery has nothing to act
# on; is_leak is all FALSE and the hard-zero step is a no-op kept only for shape.
safe_feats  <- c("own", "oh1", "oh2", "oh3", "oh4", "ot1", "ot2")
leak_feats  <- character(0)
feat_names  <- c(safe_feats, leak_feats)
is_leak     <- feat_names %in% leak_feats
PEN_LEAK    <- 1e6

message("building relative-structure feature map (within one month) ...")
feat_src <- matrix(NA_integer_, K, length(feat_names), dimnames = list(NULL, feat_names))
for (i in seq_len(K)) {
  ap <- cell_airport[i]; tg <- cell_target[i]; mo <- cell_month[i]; hh <- cell_h[i]
  feat_src[i, "own"] <- i
  others_h <- setdiff(horizons, hh)
  for (k in seq_along(others_h)) if (paste0("oh", k) %in% feat_names) feat_src[i, paste0("oh", k)] <- find_cell(ap, tg, mo, others_h[k])   # same month
  others_t <- setdiff(targets, tg)
  for (k in seq_along(others_t)) if (paste0("ot", k) %in% feat_names) feat_src[i, paste0("ot", k)] <- find_cell(ap, tg, mo, others_t[k])   # same month
}
# sanity: every feature stays in the same month (leakage-safe)
stopifnot(all(is.na(feat_src) | cell_month[feat_src] == cell_month[row(feat_src)]))

# Shrinkage CENTER = the day-16 (horizon 1) forecast of the same airport+target+month. x16_cell[i] is the row index
# of that h=1 sibling cell (always exists; horizons 1:5 are fit per group). The center for cell i in year y is
# Fmat[x16_cell[i], y] -- a leakage-safe cached forecast. A day-16 cell is its own center (self, no pull).
x16_cell <- vapply(seq_len(K), function(i)
  find_cell(cell_airport[i], cell_target[i], cell_month[i], 1L), integer(1))
stopifnot(!anyNA(x16_cell))

# Build a cell x feature design for one year-column: feature value = source cell's forecast that year, 0 if absent.
design_for_year <- function(yidx, rows = seq_len(K)) {
  M <- matrix(0, length(rows), length(feat_names), dimnames = list(NULL, feat_names))
  for (f in seq_along(feat_names)) {
    src <- feat_src[rows, f]
    ok  <- !is.na(src)
    M[ok, f] <- Fmat[src[ok], yidx]
  }
  M[is.na(M)] <- 0                       # source present but its forecast missing that year -> 0
  M
}

# ---- Shrinkage toward the day-16 forecast, per-day strength -----------------------------------------------------
# Shrink each cell toward its DAY-16 anchor Xhat_{i,16} (the horizon-1 forecast of the same airport+target+month), as
# a pure Lasso. There is NO free bias term (a fitted intercept only added variance on days where no correction
# helped). Everything is modelled as a departure from the anchor:
#
#   Yhat_i = Xhat_{i,16} + gamma_d*(Xhat_i - Xhat_{i,16}) + sum_k beta_k*(feature_{i,k} - Xhat_{i,16})
#
#   response   r_i = Y_i - Xhat_{i,16}
#   predictors every within-month feature centered as (feature - Xhat_{i,16}), INCLUDING the own forecast (a
#              penalized column, not pinned at 1), and no intercept (the anchor is added back at predict time).
# All feature slopes are penalized at factor 1 (the own coefficient gamma included: self-shrinkage). As lambda grows
# every slope -> 0 and the prediction collapses to the day-16 forecast center. Each day gets its OWN slope-penalty
# multiplier m_d (the "delta per day": larger m_d shrinks day d harder toward the day-16 forecast), chosen by
# coordinate descent on the total inner-LOYO SSE, with lambda_base co-selected.
#
# DAY 16 IS A PASS-THROUGH: day-16 cells (h = 1) get NO correction -- their prediction is exactly the raw day-16
# forecast, so day 16 is never worse than baseline. Day-16 rows are also dropped from the regression (they are their
# own center -> the own feature is identically 0 for them, so they carry no signal and would only add noise to the
# shared slopes). Days 17..20 still shrink toward the day-16 forecast.
mult_grid <- c(1, 1.5, 2.5, 5, 12, 40)               # per-day shrinkage multipliers (larger = closer to day-16 fc)
n_sweeps  <- 3
pen_slope <- ifelse(is_leak, PEN_LEAK, 1)            # all features penalized at 1 (no leakers remain)

# Fit one group and predict the held-out year. Returns predictions by row plus the chosen hyperparameters.
fit_group <- function(rows, train_cols, test_col) {
  fit_rows <- rows[cell_h[rows] != 1]                # day 16 (h=1) excluded from the fit (pass-through)
  days <- sort(unique(cell_h[fit_rows]))             # forecast days in the fit (2..5 -> day 17..20)

  # stack training rows: center on the per-cell day-16 forecast C = Fmat[x16_cell[i], year].
  # response = Y - C, predictors = features - C, noting each row's day & fold.
  stack_X <- list(); stack_r <- c(); stack_fold <- c(); stack_h <- c()
  for (yc in train_cols) {
    ok <- !is.na(Omat[fit_rows, yc]); if (!any(ok)) next
    rr <- fit_rows[ok]; hd <- cell_h[rr]; cen <- Fmat[x16_cell[rr], yc]  # day-16 forecast center (per row)
    stack_X[[length(stack_X) + 1]] <- design_for_year(yc, rr) - cen      # center each feature on day-16 forecast
    stack_r    <- c(stack_r, Omat[rr, yc] - cen)
    stack_fold <- c(stack_fold, rep(yc, sum(ok)))
    stack_h    <- c(stack_h, hd)
  }
  # no fit rows (e.g. a day-16-only group under 'target_day'): everything is pass-through
  if (length(stack_X) == 0) {
    ok  <- !is.na(Omat[rows, test_col])
    out <- setNames(rep(NA_real_, length(rows)), rows)
    out[as.character(rows[ok])] <- Fmat[rows[ok], test_col]
    return(list(pred = out, lambda = NA_real_, mult = "passthrough", leak_max = 0))
  }
  Xc  <- do.call(rbind, stack_X)
  scl <- apply(Xc, 2, sd); scl[scl < 1e-8] <- 1                          # scale only (center is the day-16 forecast)
  Zall <- sweep(Xc, 2, scl, "/")

  row_w <- function(mult) 1 / mult[match(stack_h, days)]                 # per-row feature weight = 1/m_d
  single <- ncol(Zall) == 1                                              # single-feature (own-only) test case

  # LASSO coefficients over the whole lambda grid. glmnet needs >= 2 columns, so the single-feature case uses the
  # closed-form no-intercept soft-threshold path: beta_hat = sum(zr)/sum(z^2), beta(lambda) = soft(beta_hat, lambda/mean(z^2)).
  path_at <- function(Z, r) {
    if (single) {
      z <- Z[, 1]; zz <- sum(z * z); b <- sum(z * r) / zz; thr <- lambda_grid * length(r) / zz
      matrix(sign(b) * pmax(0, abs(b) - thr), nrow = 1)                 # 1 x n_lambda
    } else {
      fit <- glmnet(Z, r, alpha = 1, lambda = lambda_grid, penalty.factor = pen_slope,
                    standardize = FALSE, intercept = FALSE)
      as.matrix(fit$beta)                                              # p x n_lambda
    }
  }
  fit_at <- function(Z, r, lam) path_at(Z, r)[, which(lambda_grid == lam)[1]]

  # inner-LOYO total SSE for a multiplier vector, over the lambda grid
  cv_curve <- function(mult) {
    w <- row_w(mult); sse <- numeric(length(lambda_grid))
    for (v in train_cols) {
      itr <- stack_fold != v; ite <- stack_fold == v
      if (!any(ite) || sum(itr) < 5) next
      B  <- path_at(Zall[itr, , drop = FALSE] * w[itr], stack_r[itr])  # p x n_lambda
      pr <- (Zall[ite, , drop = FALSE] * w[ite]) %*% B                 # n_test x n_lambda
      sse <- sse + colSums((stack_r[ite] - pr)^2)
    }
    sse
  }

  # coordinate descent on the per-day multipliers (start flat), co-selecting lambda_base
  mult <- setNames(rep(1, length(days)), days)
  best <- list(sse = Inf, lam = max(lambda_grid), mult = mult)
  for (s in seq_len(n_sweeps)) {
    changed <- FALSE
    for (d in seq_along(days)) for (m in mult_grid) {
      trial <- mult; trial[d] <- m
      sse <- cv_curve(trial); j <- which.min(sse)
      if (sse[j] < best$sse - 1e-9) { best <- list(sse = sse[j], lam = lambda_grid[j], mult = trial); mult <- trial; changed <- TRUE }
    }
    if (!changed) break
  }

  # final fit, then HARD-ZERO the leak slopes
  slope <- fit_at(Zall * row_w(best$mult), stack_r, best$lam)
  leak_before <- slope[is_leak]
  slope[is_leak] <- 0

  ok  <- !is.na(Omat[rows, test_col])
  out <- setNames(rep(NA_real_, length(rows)), rows)
  if (any(ok)) {
    rr <- rows[ok]; hd <- cell_h[rr]
    # day 16: pass through the raw forecast (no correction). days 17..20: day-16-centered blend.
    out[as.character(rr[hd == 1])] <- Fmat[rr[hd == 1], test_col]
    rr2 <- rr[hd != 1]
    if (length(rr2) > 0) {
      hd2 <- cell_h[rr2]; cen <- Fmat[x16_cell[rr2], test_col]
      Zte  <- sweep(design_for_year(test_col, rr2) - cen, 2, scl, "/") * (1 / best$mult[match(hd2, days)])
      r_hat <- as.numeric(Zte %*% slope)
      out[as.character(rr2)] <- cen + r_hat                             # Yhat = day16-forecast + centered predictor
    }
  }
  list(pred = out, lambda = best$lam,
       mult = paste(sprintf("%g", best$mult), collapse = "/"),
       leak_max = max(abs(leak_before)))
}

n_cores <- local({
  env <- suppressWarnings(as.integer(Sys.getenv("BLEND_CORES")))
  if (!is.na(env)) env
  else if (.Platform$OS.type == "windows") 1L
  else max(1L, parallel::detectCores() - 1L)
})

# group row-index lists for a grouping key
group_rows <- function(key) split(seq_len(K), key)

run_grouping <- function(label, key) {
  grps <- group_rows(key)
  message("\n== grouping '", label, "': ", length(grps), " groups, outer LOYO over ", length(years), " years ==")
  blend <- matrix(NA_real_, K, length(years), dimnames = list(cells$cell, as.character(years)))
  lam_log <- list()
  t0 <- Sys.time()
  for (yi in seq_along(years)) {
    train_cols <- setdiff(seq_along(years), yi)
    res <- parallel::mclapply(grps, function(rows) fit_group(rows, train_cols, yi),
                              mc.cores = n_cores, mc.preschedule = TRUE)
    bad <- which(vapply(res, \(r) inherits(r, "try-error"), logical(1)))
    if (length(bad)) stop("grouping ", label, " group ", names(grps)[bad[1]], " failed: ", as.character(res[[bad[1]]]))
    for (g in seq_along(grps)) blend[grps[[g]], yi] <- res[[g]]$pred
    lam_log[[yi]] <- tibble(grouping = label, test_year = years[yi], group = names(grps),
                            lambda = vapply(res, \(r) r$lambda, numeric(1)),
                            mult = vapply(res, \(r) r$mult, character(1)),
                            leak_max_coef = vapply(res, \(r) r$leak_max, numeric(1)))
    el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    message(sprintf("  year %d/%d (%s)  [%.0fs, ~%.0fs left]",
                    yi, length(years), years[yi], el, el / yi * (length(years) - yi)))
  }
  write_csv(list_rbind(lam_log), file.path(out_dir, paste0("pooled_lambda_", label, ".csv")))
  blend
}

message("fitting with ", n_cores, " core(s)")
own_pred <- Fmat                                           # baseline = the cached full-model forecast
blend_by_grouping <- list(
  target     = run_grouping("target",     cell_target),
  target_day = run_grouping("target_day", paste(cell_target, cell_h, sep = "|"))
)

# ---- Scoring ----------------------------------------------------------------------------------------------------
# For each grouping, score only on (cell, year) pairs scorable by both the shrinkage layer and the baseline.
wmean <- function(x, w) sum(x * w, na.rm = TRUE) / sum(w[!is.na(x)])
rmean <- function(M) { v <- rowMeans(M, na.rm = TRUE); v[is.nan(v)] <- NA; v }
own_se_all <- (own_pred - Omat)^2

score_grouping <- function(label, blend_pred) {
  blend_se <- (blend_pred - Omat)^2
  own_se   <- own_se_all
  scored <- !is.na(blend_se) & !is.na(own_se)
  blend_se[!scored] <- NA; own_se[!scored] <- NA
  score <- cells |>
    mutate(n_years = rowSums(scored), blend_mse = rmean(blend_se), own_mse = rmean(own_se))

  by_target_day <- score |>
    mutate(day = 15 + h) |>
    group_by(target, day) |>
    summarise(blend_mse = wmean(blend_mse, n_years), own_mse = wmean(own_mse, n_years),
              n = sum(n_years), .groups = "drop") |>
    mutate(pct_change = 100 * (blend_mse - own_mse) / own_mse)
  by_target <- score |>
    group_by(target) |>
    summarise(blend_mse = wmean(blend_mse, n_years), own_mse = wmean(own_mse, n_years),
              n = sum(n_years), .groups = "drop") |>
    mutate(pct_change = 100 * (blend_mse - own_mse) / own_mse)
  overall <- score |>
    summarise(blend_mse = wmean(blend_mse, n_years), own_mse = wmean(own_mse, n_years),
              n = sum(n_years)) |>
    mutate(pct_change = 100 * (blend_mse - own_mse) / own_mse)

  message("\n==== Day-16 shrinkage vs base forecast (grouping '", label, "'), 15 airports, days 16-20, 10-year LOYO ====")
  cat("By target:\n"); print(by_target, n = 50)
  cat("\nBy target x day:\n"); print(by_target_day, n = 50)
  cat("\nOverall:\n"); print(overall)
  write_csv(mutate(score, grouping = label),         file.path(out_dir, paste0("cell_mse_", label, ".csv")))
  write_csv(by_target_day,                           file.path(out_dir, paste0("mse_by_target_day_", label, ".csv")))
  write_csv(by_target,                               file.path(out_dir, paste0("mse_by_target_", label, ".csv")))
  mutate(overall, grouping = label)
}

overall_both <- imap(blend_by_grouping, \(P, label) score_grouping(label, P)) |> list_rbind()
cat("\n==== Overall comparison across groupings ====\n"); print(overall_both)
write_csv(overall_both, file.path(out_dir, "mse_overall.csv"))
message("\nwrote outputs to ", normalizePath(out_dir))

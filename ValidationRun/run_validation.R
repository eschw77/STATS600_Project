# Run the whole validation on one .rda file and print the MSE tables in the layout of the slides.
#
# Usage, from any directory:
#   Rscript ValidationRun/run_validation.R <new_data.rda> [out_dir] [--in-sample] [--keep]
#
# Runs prepare_data.R, impute_data.R and predict_new_data.R in that order and stops if one fails. out_dir defaults to
# ValidationRun/results/<file name>_<time>, so a run never replaces the results of an earlier one.
# --in-sample is passed to predict_new_data.R: for testing on training data only, never to be reported.
# --keep keeps the intermediate files the three scripts hand to each other and their diagnostic CSVs (cleaning and
# imputation logs). Without it a successful run leaves only the files below; a failed run keeps everything.
#
# The tables follow the slide "Accuracy on the target airports": MSE with skill vs climatology in brackets, for the
# target airports and for all airports. Nothing is recomputed or dropped: test_mse.csv has every number unrounded (and
# the all-days skill, which the slide layout leaves out) and predictions.csv has every single forecast.
#
# Leaves in out_dir:
#   predictions.csv                every forecast
#   run.log                        what each script printed, then the MSE tables as printed
#   test_mse.csv, mse_table.tex    only when the data has actual temperatures for days 16-20 to score against

args      <- commandArgs(trailingOnly = TRUE)
in_sample <- "--in-sample" %in% args
keep      <- "--keep" %in% args
args      <- setdiff(args, c("--in-sample", "--keep"))
if (!length(args) %in% 1:2) stop("usage: Rscript ValidationRun/run_validation.R <new_data.rda> [out_dir] [--in-sample] [--keep]")
rda <- normalizePath(args[1], mustWork = TRUE)
if (length(args) == 2) {
  out_dir <- args[2]
  if (file.exists(file.path(out_dir, "predictions.csv"))) stop(out_dir, " already has results; choose another out_dir")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  out_dir <- normalizePath(out_dir, mustWork = TRUE)
}

# The three scripts must run from the repository root
this_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
this_file <- gsub("~+~", " ", this_file, fixed = TRUE)                      # Rscript's encoding of spaces
setwd(file.path(dirname(normalizePath(this_file)), ".."))
if (length(args) == 1) {
  run     <- paste0(tools::file_path_sans_ext(basename(rda)), "_", format(Sys.time(), "%Y%m%d_%H%M%S"))
  out_dir <- file.path("ValidationRun", "results", run)
  dir.create(out_dir, recursive = TRUE)
}

# ---- The three steps --------------------------------------------------------------------------------------------
run_step <- function(script, step_args) {
  message("Running ", script, " ...")
  log    <- file.path(out_dir, sub("R$", "log", script))
  status <- system2(file.path(R.home("bin"), "Rscript"), shQuote(c(file.path("ValidationRun", script), step_args)),
                    stdout = log)                                           # warnings and errors still reach the screen
  if (status != 0) stop(script, " failed; its output is in ", log, call. = FALSE)
}
run_step("prepare_data.R", c(rda, out_dir))
run_step("impute_data.R", out_dir)
run_step("predict_new_data.R", c(out_dir, if (in_sample) "--in-sample"))

# ---- Tidy up: one log, and no intermediate files unless --keep ---------------------------------------------------
steps    <- c("prepare_data.R", "impute_data.R", "predict_new_data.R")
step_log <- file.path(out_dir, sub("R$", "log", steps))
run_log  <- file.path(out_dir, "run.log")
writeLines(unlist(Map(\(s, l) c(paste("=====", s, "====="), readLines(l), ""), steps, step_log)), run_log)
file.remove(step_log)
if (!keep) {
  intermediate <- c("inputs.rds", "features.rds", "features_imputed.rds", "normals.rds", "actuals.csv",
                    "clean_log.csv", "imputation_own.csv", "imputation_network.csv")
  unlink(file.path(out_dir, intermediate))
}

# ---- The tables -------------------------------------------------------------------------------------------------
mse_file <- file.path(out_dir, "test_mse.csv")
if (!file.exists(mse_file)) {
  # The usual case for the held-out test data: it has days 1-15 of each month, and days 16-20 are what we forecast
  cat("Forecast-only run: days 16-20 are blank in this data, so there is no MSE table.\n",
      "Forecasts of days 16-20:", file.path(out_dir, "predictions.csv"), "\n",
      "For the Google Sheet: Rscript ValidationRun/FormatValData/formatScript.R", out_dir, "\n")
  quit(status = 0)
}
tab  <- read.csv(mse_file)
rows <- c("Max temp", "Mean temp", "Min temp", "All three")
days <- c(paste("Day", 16:20), "All days")

# One airport group as a character matrix, e.g. "23.3 (.69)"; "--" where nothing could be scored
slide_table <- function(g) {
  cell <- function(row, day) {
    x <- g[g$row == row & g$day == day, ]
    if (nrow(x) == 0) return("--")
    mse <- sprintf("%.1f", x$MSE)
    if (day == "All days") mse else paste0(mse, " (", sub("^(-?)0\\.", "\\1.", sprintf("%.2f", x$skill)), ")")
  }
  t(sapply(rows, \(r) sapply(days, \(d) cell(r, d))))
}

latex_table <- function(m) {
  line <- \(x) paste0(paste(x, collapse = " & "), " \\\\")
  bold <- \(x) paste0("\\textbf{", x, "}")
  body <- sapply(rows, \(r) line(if (r == "All three") bold(c(r, m[r, ])) else c(r, m[r, ])))
  c("\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule", line(c("", days)), "\\midrule",
    body[1:3], "\\midrule", body[4], "\\bottomrule", "\\end{tabular}")
}

text <- tex <- character()
if (in_sample) {
  text <- "*** IN-SAMPLE RUN, for testing only. Do not report these numbers. ***"
  tex  <- "% IN-SAMPLE RUN, for testing only. Do not report these numbers."
}
for (a in unique(tab$airports)) {
  m     <- slide_table(tab[tab$airports == a, ])
  title <- paste0(a, ": test MSE (°F²), skill vs. climatology in brackets")
  text  <- c(text, "", title, capture.output(print(m, quote = FALSE, right = TRUE, width = 200)))
  tex   <- c(tex, paste("%", a), latex_table(m), "")
}
cat(c("===== MSE tables =====", text), file = run_log, sep = "\n", append = TRUE)
writeLines(tex, file.path(out_dir, "mse_table.tex"))
writeLines(text)
cat("\nEverything is in", out_dir, "\n")

# Run the whole validation on one .rda file and print the MSE tables in the layout of the slides.
#
# Usage, from any directory:
#   Rscript ValidationRun/run_validation.R <new_data.rda> [out_dir] [--in-sample]
#
# Runs prepare_data.R, impute_data.R and predict_new_data.R in that order and stops if one fails. out_dir defaults to
# ValidationRun/results/<file name>_<time>, so a run never replaces the results of an earlier one.
# --in-sample is passed to predict_new_data.R: for testing on training data only, never to be reported.
#
# The tables follow the slide "Accuracy on the target airports": MSE with skill vs climatology in brackets, for the
# target airports and for all airports. Nothing is recomputed or dropped: test_mse.csv has every number unrounded (and
# the all-days skill, which the slide layout leaves out) and predictions.csv has every single forecast.
#
# Adds to the outputs of the three scripts, in out_dir:
#   mse_table.txt, mse_table.tex   the tables, as printed and as LaTeX tabulars for the slides
#   <script>.log                   what each script printed

args      <- commandArgs(trailingOnly = TRUE)
in_sample <- "--in-sample" %in% args
args      <- setdiff(args, "--in-sample")
if (!length(args) %in% 1:2) stop("usage: Rscript ValidationRun/run_validation.R <new_data.rda> [out_dir] [--in-sample]")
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

# ---- The tables -------------------------------------------------------------------------------------------------
mse_file <- file.path(out_dir, "test_mse.csv")
if (!file.exists(mse_file)) {
  cat("No actual temperatures for days 16-20 in this data, so no MSE. Forecasts:", file.path(out_dir, "predictions.csv"), "\n")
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
writeLines(text, file.path(out_dir, "mse_table.txt"))
writeLines(tex, file.path(out_dir, "mse_table.tex"))
writeLines(text)
cat("\nEverything is in", out_dir, "\n")

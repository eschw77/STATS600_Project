# Check, cell by cell, that sheet_column.txt from formatScript.R holds the forecasts of the validation run.
#
# Usage, after formatScript.R (from any directory; the run_dir path is relative to where you run it):
#   Rscript ValidationRun/FormatValData/checkFormat.R <run_dir>
#
# This check does not reuse formatScript.R's logic. It lines sheetform.txt up with sheet_column.txt row by row, splits
# each row name AIRPORT_<month>_<day>_<stat> into its parts, and looks the forecast up in predictions.csv by filtering
# on airport, target, lead (day - 15) and origin month (origin on the 15th). Every row must match one forecast to within
# rounding, or be blank where the run has no forecast. It also checks that no forecast for a sheet airport is left out.
#
# Only if something fails: writes <run_dir>/sheet_check.csv, one row per sheet row, with the value in the column, the
# forecast it should be, the origin and date it comes from, and whether they match, and exits with status 1.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript ValidationRun/FormatValData/checkFormat.R <run_dir>")
run_dir   <- args[1]
pred_file <- file.path(run_dir, "predictions.csv")
col_file  <- file.path(run_dir, "sheet_column.txt")
# sheetform.txt sits next to this script, wherever the script is run from
this_file <- gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1]), fixed = TRUE)
template  <- file.path(dirname(normalizePath(this_file)), "sheetform.txt")
for (f in c(pred_file, col_file, template)) if (!file.exists(f)) stop("no ", f)

problems <- character()
fail <- function(...) problems <<- c(problems, paste0(...))

# ---- Line up the row names with the column ------------------------------------------------------------------------
keys  <- readLines(template, warn = FALSE)
keys  <- keys[seq_len(max(which(trimws(keys) != "")))]          # ignore trailing empty lines only
col   <- readLines(col_file, warn = FALSE)
if (length(col) != length(keys)) fail("sheet_column.txt has ", length(col), " lines, sheetform.txt has ", length(keys))
if (trimws(keys[1]) != "Group") fail("first line of sheetform.txt is '", keys[1], "', expected 'Group'")
if (length(col) >= 1 && col[1] != "") fail("first line of sheet_column.txt (the Group cell) is '", col[1], "', expected blank")
n     <- min(length(keys), length(col))
keys  <- trimws(keys[2:n])
cells <- trimws(col[2:n])
if (anyDuplicated(keys)) fail("sheetform.txt repeats row names: ", paste(unique(keys[duplicated(keys)]), collapse = " "))

# ---- Parse each row name independently ----------------------------------------------------------------------------
parts <- strsplit(keys, "_", fixed = TRUE)
ok    <- lengths(parts) == 4
if (any(!ok)) fail("row names not of the form AIRPORT_month_day_stat: ", paste(head(keys[!ok], 5), collapse = " "))
parts <- lapply(parts, \(x) if (length(x) == 4) x else rep(NA_character_, 4))
sheet <- data.frame(row     = seq_along(keys) + 1,              # line number in the sheet (Group is line 1)
                    key     = keys,
                    airport = vapply(parts, `[`, "", 1),
                    month   = suppressWarnings(as.integer(vapply(parts, `[`, "", 2))),
                    day     = suppressWarnings(as.integer(vapply(parts, `[`, "", 3))),
                    stat    = vapply(parts, `[`, "", 4),
                    cell    = cells)
bad <- ok & (!sheet$month %in% 1:12 | !sheet$day %in% 16:20 | !sheet$stat %in% c("max", "mean", "min"))
if (any(bad)) fail("row names with an impossible month, day or stat: ", paste(head(keys[bad], 5), collapse = " "))

# ---- Look every row up in the predictions -------------------------------------------------------------------------
p <- read.csv(pred_file, colClasses = c(airport = "character", target = "character", origin = "Date", date = "Date"))
if (any(p$date != p$origin + p$h)) fail("predictions.csv has rows where date != origin + h")
p_month <- as.integer(format(p$origin, "%m"))
p_mday  <- as.integer(format(p$origin, "%d"))

sheet$expected <- NA_real_
sheet$origin   <- as.Date(NA)
sheet$date     <- as.Date(NA)
sheet$n_found  <- 0L
used <- integer()
for (i in seq_len(nrow(sheet))) {
  s <- sheet[i, ]
  if (is.na(s$month) || is.na(s$day)) next
  hit <- which(p$airport == s$airport & p$target == paste0("t", s$stat) & p$h == s$day - 15 &
                 p_month == s$month & p_mday == 15)
  sheet$n_found[i] <- length(hit)
  if (length(hit) == 1) {
    sheet$expected[i] <- p$pred[hit]
    sheet$origin[i]   <- p$origin[hit]
    sheet$date[i]     <- p$date[hit]
    used <- c(used, hit)
  }
}

value <- suppressWarnings(as.numeric(sheet$cell))
sheet$status <- with(sheet, ifelse(
  n_found > 1,                              "several forecasts match this row",
  ifelse(n_found == 0 & cell == "",         "ok (blank, no forecast)",
  ifelse(n_found == 0,                      "value but no forecast in the run",
  ifelse(cell == "",                        "blank but the run has a forecast",
  ifelse(is.na(value),                      "not a number",
  ifelse(abs(value - expected) <= 1e-9 * pmax(1, abs(expected)), "ok", "wrong value")))))))
sheet$difference <- value - sheet$expected

# A forecast that should be in the sheet but no row picked it up (it would mean a row name is wrong)
in_sheet <- p$airport %in% sheet$airport
missed   <- setdiff(which(in_sheet), used)
if (length(missed)) fail(length(missed), " forecasts for sheet airports are in no sheet row, e.g. ",
                         paste(head(paste(p$airport, p$origin, p$target, p$h)[missed], 5), collapse = "; "))

# ---- Report -------------------------------------------------------------------------------------------------------
cat("Rows checked:", nrow(sheet), "\n")
print(table(sheet$status), quote = FALSE)
not_ok <- sheet[!startsWith(sheet$status, "ok"), ]
if (nrow(not_ok)) {
  fail(nrow(not_ok), " rows do not match")
  cat("\nFirst rows that do not match:\n")
  print(head(not_ok[c("row", "key", "cell", "expected", "status")], 20), row.names = FALSE)
}
if (length(problems)) {
  write.csv(sheet, file.path(run_dir, "sheet_check.csv"), row.names = FALSE)
  cat("Row-by-row results in", file.path(run_dir, "sheet_check.csv"), "\n")
  cat("\nFAILED:\n", paste0("  - ", problems, "\n"), sep = "")
  quit(status = 1)
}
cat("\nPASSED: every row matches the run's forecasts.\n")

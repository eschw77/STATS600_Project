# Turn the forecasts of a validation run into one column in the order of sheetform.txt (next to this script), ready to paste
# into the Google Sheet.
#
# Usage (from any directory; the run_dir path is relative to where you run it):
#   Rscript ValidationRun/FormatValData/formatScript.R <run_dir or predictions.csv>
#
# Each line of sheetform.txt after the header is AIRPORT_<month>_<day>_<stat>, for example ABQ_3_17_mean: the forecast
# of the mean temperature at ABQ on 17 March, made from the window ending on 15 March. <month> is the month of the
# origin (the 15th), <day> is 15 + lead, and <stat> max/mean/min is tmax/tmean/tmin.
#
# Writes <run_dir>/sheet_column.txt: a blank first line for the Group row (fill in the group name in the sheet), then
# one forecast per line in the sheet's order, blank where the run has no forecast. On a Mac it is also copied to the
# clipboard: click the Group cell of the column in the sheet and paste.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript ValidationRun/FormatValData/formatScript.R <run_dir or predictions.csv>")
pred_file <- if (dir.exists(args[1])) file.path(args[1], "predictions.csv") else args[1]
if (!file.exists(pred_file)) stop("no ", pred_file)

# sheetform.txt sits next to this script, wherever the script is run from
this_file <- gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1]), fixed = TRUE)
template  <- file.path(dirname(normalizePath(this_file)), "sheetform.txt")
if (!file.exists(template)) stop("no ", template)
keys <- trimws(readLines(template, warn = FALSE))
keys <- keys[keys != ""][-1]                                     # drop the "Group" header

p <- read.csv(pred_file, colClasses = c(airport = "character", target = "character", origin = "Date"))
p$month <- as.integer(format(p$origin, "%m"))
p$day   <- 15L + as.integer(p$h)
p$stat  <- sub("^t", "", p$target)                               # tmax -> max
if (any(format(p$origin, "%d") != "15")) stop("expected every origin to be the 15th of a month")
if (any(tapply(p$origin, paste(p$airport, p$month), \(o) length(unique(o))) > 1))
  stop("some month has more than one origin (data from several years?): the sheet has one slot per month")

p$key <- paste(p$airport, p$month, p$day, p$stat, sep = "_")
value <- p$pred[match(keys, p$key)]

missing <- keys[is.na(value)]
if (length(missing)) message(length(missing), " of ", length(keys), " cells have no forecast and are left blank, e.g. ",
                             paste(head(missing, 5), collapse = " "))
extra <- setdiff(p$key, keys)
if (length(extra)) message(length(unique(extra)), " forecasts are not in the sheet and are left out (other airports)")

out  <- c("", ifelse(is.na(value), "", format(value, digits = 15, trim = TRUE)))
dest <- file.path(dirname(pred_file), "sheet_column.txt")
writeLines(out, dest)
cat("Wrote", length(out), "lines to", dest, "\n")

if (Sys.info()[["sysname"]] == "Darwin") {
  con <- pipe("pbcopy", "w"); writeLines(out, con); close(con)
  cat("Copied to the clipboard: paste it into the Group cell of your column, then type the group name there.\n")
}

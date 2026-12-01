# Run from the project root:
# Rscript --vanilla ModelFittingScratchWork/BEN/run_network_forward.R rstyle
# Rscript --vanilla ModelFittingScratchWork/BEN/run_network_forward.R loyo
# Rscript --vanilla ModelFittingScratchWork/BEN/run_network_forward.R all
# Optional second argument: tmean OR tmax,tmean,tmin (default: tmean).
args <- commandArgs(trailingOnly = TRUE)
protocol <- if (length(args)) args[1L] else 'rstyle'
targets <- if (length(args) > 1L) strsplit(args[2L], ',', fixed = TRUE)[[1L]] else 'tmean'
script <- sub('^--file=', '', commandArgs()[grepl('^--file=', commandArgs())][1L])
ben <- dirname(normalizePath(script, winslash = '/'))
project <- normalizePath(file.path(ben, '..', '..'), winslash = '/')
source(file.path(ben, 'network_forward_selection.R'))
source(file.path(ben, 'compare_network_forward.R'))
protocols <- if (protocol == 'all') c('rstyle', 'loyo') else protocol
for (phase in protocols) {
  run_network_forward_selection(project, protocol = phase, targets = targets)
  compare_network_forward_selection(project, protocol = phase)
}

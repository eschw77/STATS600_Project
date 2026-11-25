# Set up the project's R environment and register its Jupyter kernel.
#
# Run from the project root:
#   Rscript setup.R
#
# 1. Restores the packages pinned in renv.lock into the project library (renv/library).
#    On macOS, falls back to building data.table without OpenMP if the normal build fails.
# 2. Installs the "R (STATS600 renv)" kernel from jupyter/kernels/stats600-r into
#    your user Jupyter kernels directory, filling in this machine's R binary and
#    project path.

if (!file.exists("renv.lock")) {
  stop("Run this script from the project root (the folder containing renv.lock).")
}

project_dir <- normalizePath(getwd(), winslash = "/")
Sys.setenv(RENV_PROJECT = project_dir)

if (!requireNamespace("renv", quietly = TRUE)) {
  source(file.path("renv", "activate.R"))  # bootstraps renv if it is missing
}

is_mac <- Sys.info()[["sysname"]] == "Darwin"

# Warn when this R differs from the one renv.lock was made with. An older R often has no
# prebuilt CRAN binaries for the pinned versions, so packages are compiled from source.
lock_r <- local({
  lock <- readLines("renv.lock", warn = FALSE)
  m <- regmatches(lock, regexpr('"Version": "[0-9.]+"', lock))[1]  # first one is R's
  sub('.*"([0-9.]+)"', "\\1", m)
})
this_r <- paste(R.version$major, R.version$minor, sep = ".")
if (!identical(sub("\\.[0-9]+$", "", lock_r), sub("\\.[0-9]+$", "", this_r))) {
  message("Note: renv.lock was made with R ", lock_r, " but this is R ", this_r, ". ",
          "Packages without a binary for your R will be built from source.")
}
if (is_mac && R.version$arch == "x86_64" &&
    identical(suppressWarnings(system("sysctl -n sysctl.proc_translated", intern = TRUE)), "1")) {
  message("Note: this is the Intel (x86_64) build of R running under Rosetta on an Apple ",
          "Silicon Mac. The arm64 build from CRAN is faster and has more binaries available.")
}

# data.table on macOS: when built from source, its configure script falls back to Homebrew's
# libomp if R's own OpenMP setup fails. The compiled code then needs newer OpenMP symbols
# (e.g. ___kmpc_dispatch_deinit) than the libomp bundled with R provides, so the package
# fails its load test. If that happens, rebuild it without OpenMP (single-threaded data.table,
# which is fine at this project's data size). The override is scoped to that one install.
restore_data_table_without_openmp <- function() {
  makevars <- tempfile("Makevars-")
  on.exit(unlink(makevars), add = TRUE)
  user_makevars <- Sys.getenv("R_MAKEVARS_USER", file.path(Sys.getenv("HOME"), ".R", "Makevars"))
  writeLines(c(
    if (file.exists(user_makevars) && !grepl(" ", user_makevars)) paste("include", user_makevars),
    # read after data.table's src/Makevars, so these replace its OpenMP flags
    "PKG_CFLAGS = $(C_VISIBILITY)",
    "PKG_LIBS = $(C_VISIBILITY) -lz"
  ), makevars)
  old <- Sys.getenv("R_MAKEVARS_USER", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("R_MAKEVARS_USER") else Sys.setenv(R_MAKEVARS_USER = old),
          add = TRUE)
  Sys.setenv(R_MAKEVARS_USER = makevars)
  renv::restore(project = project_dir, packages = "data.table", prompt = FALSE, rebuild = TRUE)
}

if (is_mac) {
  ok <- tryCatch({
    renv::restore(project = project_dir, packages = "data.table", prompt = FALSE)
    TRUE
  }, error = function(e) FALSE)
  if (!ok) {
    message("\ndata.table failed to build with OpenMP; retrying without OpenMP ",
            "(see the comment in setup.R).\n")
    restore_data_table_without_openmp()
  }
}

renv::restore(project = project_dir, prompt = FALSE)

kernel_name <- "stats600-r"
template_dir <- file.path("jupyter", "kernels", kernel_name)

user_kernels_dir <- switch(
  Sys.info()[["sysname"]],
  Darwin = file.path(Sys.getenv("HOME"), "Library", "Jupyter", "kernels"),
  Windows = file.path(Sys.getenv("APPDATA"), "jupyter", "kernels"),
  {
    data_home <- Sys.getenv("XDG_DATA_HOME", file.path(Sys.getenv("HOME"), ".local", "share"))
    file.path(data_home, "jupyter", "kernels")
  }
)

dest <- file.path(user_kernels_dir, kernel_name)
dir.create(dest, recursive = TRUE, showWarnings = FALSE)

for (f in list.files(template_dir, full.names = TRUE)) {
  file.copy(f, dest, overwrite = TRUE)
}

r_bin <- normalizePath(file.path(R.home("bin"), "R"), winslash = "/")
spec <- readLines(file.path(template_dir, "kernel.json"))
spec <- gsub("{R_BIN}", r_bin, spec, fixed = TRUE)
spec <- gsub("{PROJECT_DIR}", project_dir, spec, fixed = TRUE)
writeLines(spec, file.path(dest, "kernel.json"))

message("Installed Jupyter kernel '", kernel_name, "' to ", dest)

.warn_spur_inference <- function(q, nrep, tests = list(), level = NULL,
                                 all_directions = FALSE, advisories = character()) {
  notes <- character()
  merged <- unique(c(as.character(advisories),
                     unlist(lapply(tests, function(t) as.character(t$advisories)))))
  all_directions <- isTRUE(all_directions) || ("all_positive_directions" %in% merged) ||
    any(vapply(tests, function(t) isTRUE(t$all_directions), logical(1)))
  if (q >= 40L || ("large_q" %in% merged) || all_directions) {
    scope <- if (all_directions) " uses all positive directions and" else ""
    notes <- c(notes, sprintf("q=%d%s retains higher spatial frequencies. Results can be sensitive to local noise.", q, scope))
  }
  if (is.null(level)) {
    alphas <- c(1L, 5L, 10L)
    unattainable <- alphas[nrep + 1L < 100L %/% alphas]
    if (length(unattainable)) {
      notes <- c(notes, sprintf("With nrep=%d, the minimum p-value is %.4g. Rejection is unattainable at %s.",
                                nrep, 1 / (nrep + 1), paste0(unattainable, "%", collapse = ", ")))
    }
    for (nm in names(tests)) {
      t_obj <- tests[[nm]]
      tp <- t_obj$best_tuning_power
      if ("low_tuning_power" %in% t_obj$advisories && !is.null(tp) && is.finite(tp)) {
        notes <- c(notes, sprintf("%s did not reach the 50%% tuning target. The best estimated power was %.1f%%.", nm, 100 * tp))
      }
    }
  } else {
    if (q <= 5L) {
      notes <- c(notes, sprintf("q=%d provides few spatial contrasts for estimating the half-life.", q))
    }
    if (nrep / (nrep + 1) < level / 100) {
      notes <- c(notes, sprintf("With nrep=%d, the minimum p-value is %.4g. The %g%% confidence set necessarily covers [0, infinity].",
                                nrep, 1 / (nrep + 1), level))
    }
    if ("endpoint_resolution_limit" %in% merged) {
      notes <- c(notes, "Numeric bracket reaches an extreme boundary where the exact endpoint null was rejected.")
    }
  }
  if ("uninformative_within_profile" %in% merged) {
    notes <- c(notes, "Model covariance is numerically indistinguishable under this profile; results reflect conservative full-domain behavior.")
  }
  if (length(notes)) warning(paste(notes, collapse = " "), call. = FALSE)
}

.draw_blocks <- function(q, nrep, nrep_tune, seed, draws, tuning_draws, tune, rng_id = NULL) {
  q <- .integer_option(q, "q")
  if (is.null(draws)) {
    if (!is.null(tuning_draws)) stop("Supply an inference draw block", call. = FALSE)
    if (is.null(seed)) {
      stop("seed = NULL is unsupported in 0.6.0; supply an integer seed in [0, 2^32 - 1] or explicit draws",
           call. = FALSE)
    }
    seed <- .uint32_option(seed, "seed")
    nrep <- if (is.null(nrep)) 100000L else .integer_option(nrep, "nrep")
    b_tune <- if (tune) {
      if (is.null(nrep_tune)) 100000L else .integer_option(nrep_tune, "nrep_tune", 19L)
    } else {
      0L
    }
  } else {
    draws <- .real_matrix(draws, "Inference draws")
    if (nrow(draws) != q || (!is.null(nrep) &&
        .integer_option(nrep, "nrep") != ncol(draws))) {
      stop("Inference draws must have dimensions q by nrep", call. = FALSE)
    }
    nrep <- ncol(draws)
    if (tune) {
      if (is.null(tuning_draws)) stop("Diagnostics require a separate tuning draw block", call. = FALSE)
      tuning_draws <- .real_matrix(tuning_draws, "Tuning draws")
      if (nrow(tuning_draws) != q || (!is.null(nrep_tune) &&
          .integer_option(nrep_tune, "nrep_tune", 19L) != ncol(tuning_draws))) {
        stop("Tuning draws must have q rows matching nrep_tune", call. = FALSE)
      }
      b_tune <- ncol(tuning_draws)
    } else {
      if (!is.null(tuning_draws)) stop("Half-life uses one supplied draw block", call. = FALSE)
      b_tune <- 0L
    }
    seed <- NULL
    rng_id <- NULL
  }
  list(
    draws = draws,
    tuning_draws = tuning_draws,
    seed = seed,
    nrep = nrep,
    nrep_tune = if (tune) b_tune else NULL,
    simulation = list(q = q, requested_draws = nrep,
                      inference_draws = nrep, tuning_draws = b_tune,
                      seed = seed, rng_id = rng_id)
  )
}

.complete_coordinate_mask <- function(data, cols) {
  keep <- rep(TRUE, nrow(data))
  for (name in cols) {
    col <- data[[name]]
    if (!is.numeric(col) || !is.null(dim(col))) {
      stop("Coordinate column '", name, "' must be numeric", call. = FALSE)
    }
    if (any(is.infinite(col))) {
      stop("Coordinate column '", name, "' contains non-finite values", call. = FALSE)
    }
    keep <- keep & !is.na(col)
  }
  keep
}

.spur_coords <- function(data, lon, lat, coords_euclidean) {
  .read_coordinates(data, .coordinate_columns(lon, lat, coords_euclidean), !is.null(lon))
}

.spur_sites <- function(data, sample, row_idx, lon, lat, coords_euclidean, cluster) {
  coords <- .spur_coords(sample, lon, lat, coords_euclidean)
  rows <- rownames(sample)
  if (is.null(rows)) rows <- as.character(seq_len(nrow(sample)))
  group <- NULL
  if (!is.null(cluster)) {
    if (is.character(cluster) && length(cluster) == 1L && is.null(dim(cluster))) {
      if (is.na(cluster) || !cluster %in% names(sample)) {
        stop("Spatial cluster column '", cluster, "' is missing", call. = FALSE)
      }
      group <- sample[[cluster]]
    } else {
      if (!is.null(dim(cluster))) {
        stop("Supply one nonmissing cluster label per observation", call. = FALSE)
      }
      if (length(cluster) == nrow(data)) {
        group <- cluster[row_idx]
      } else if (length(cluster) == nrow(sample)) {
        group <- cluster
      } else {
        stop("Supply one nonmissing cluster label per observation", call. = FALSE)
      }
    }
  }
  .make_sites(coords, rows, group)
}

.response <- function(data, name) {
  values <- data[[name]]
  if (!is.numeric(values) || !is.null(dim(values)) || any(!is.finite(values))) {
    stop("Response '", name, "' must name a finite numeric column", call. = FALSE)
  }
  as.double(values)
}

.levels_name <- function(formula) {
  if (is.character(formula) && length(formula) == 1L && !grepl("~", formula, fixed = TRUE)) {
    return(formula)
  }
  formula <- stats::as.formula(formula)
  if (length(formula) == 3L && !identical(as.character(formula[[3L]]), "1")) {
    stop("Levels diagnostics take one response column", call. = FALSE)
  }
  lhs <- formula[[2L]]
  if (!is.symbol(lhs)) stop("Specify a response column name", call. = FALSE)
  as.character(lhs)
}

.spur_fit <- function(formula, data, require_full_rank = TRUE) {
  .require_data_frame(data)
  formula <- stats::as.formula(formula)
  if (.has_offset(formula, data)) stop("SPUR does not support a regression offset", call. = FALSE)
  model <- stats::lm(formula, data = data, x = TRUE, y = TRUE, na.action = stats::na.omit)
  x <- .real_matrix(model$x, "Fitted design")
  if (!is.numeric(model$y) || !is.null(dim(model$y)) || any(!is.finite(model$y))) {
    stop("SPUR requires one finite numeric response", call. = FALSE)
  }
  if (require_full_rank) {
    .coefficient_bread(x, colnames(x))
  }
  idx <- match(rownames(x), rownames(data))
  list(model = model, x = x, y = as.double(model$y),
       sample = data[idx, , drop = FALSE], row_idx = idx)
}

.explicit_design <- function(formula, design, data) {
  if (!is.character(formula) || length(formula) != 1L || is.na(formula) ||
      !nzchar(trimws(formula)) || grepl("~", formula, fixed = TRUE)) {
    stop("When design is supplied, pass the response column name without '~'", call. = FALSE)
  }
  y <- .response(data, trimws(formula))
  labeled <- FALSE
  design_rows <- NULL
  if (is.character(design) && is.null(dim(design))) {
    col_names <- unname(design)
    if (anyNA(col_names) || any(!nzchar(col_names))) {
      stop("design column names must be nonempty strings", call. = FALSE)
    }
    missing <- setdiff(col_names, names(data))
    if (length(missing)) {
      stop("Design column '", missing[1L], "' is missing", call. = FALSE)
    }
    cols <- lapply(col_names, function(name) {
      col <- data[[name]]
      if (!is.numeric(col) || !is.null(dim(col)) || any(!is.finite(col))) {
        stop("Design column '", name, "' must be finite and numeric", call. = FALSE)
      }
      as.double(col)
    })
    x <- do.call(cbind, c(list(rep(1, nrow(data))), cols))
  } else if (is.matrix(design)) {
    x <- .real_matrix(design, "Residual design")
    labeled <- !is.null(rownames(design))
    design_rows <- rownames(design)
  } else if (is.data.frame(design)) {
    if (ncol(design) == 0L || any(!vapply(design, function(v) is.numeric(v) && is.null(dim(v)), logical(1)))) {
      stop("Residual design must contain only finite numeric columns", call. = FALSE)
    }
    x <- .real_matrix(as.matrix(design), "Residual design")
    labeled <- TRUE
    design_rows <- rownames(design)
  } else {
    stop("design must be column names, a numeric matrix, or a numeric data frame", call. = FALSE)
  }
  if (nrow(x) != nrow(data)) {
    stop("design rows must match data rows", call. = FALSE)
  }
  if (labeled) {
    if (anyNA(rownames(data)) || anyNA(design_rows) ||
        anyDuplicated(rownames(data)) || anyDuplicated(design_rows)) {
      stop("Residual design row names do not match data row names", call. = FALSE)
    }
    if (!identical(design_rows, rownames(data))) {
      idx <- match(rownames(data), design_rows)
      if (anyNA(idx)) {
        stop("Residual design row names do not match data row names", call. = FALSE)
      }
      x <- x[idx, , drop = FALSE]
    }
  }
  list(x = x, y = y, sample = data, row_idx = seq_len(nrow(data)))
}

.diagnostic <- function(out, type, rows, simulation, longitude, execution,
                        n_sites = length(rows), sites = NULL) {
  structure(c(out, list(test = type),
    if (!is.null(rows)) list(observations = rows),
    if (!is.null(sites)) list(sites = sites),
    list(n_obs = length(rows), n_sites = n_sites,
         coordinate_units = if (longitude) "meters" else "coordinate units",
         normalization = "sample diameter", statistic_normalization = "unit_trace",
         simulation = simulation, execution = execution, backend = "rust")),
    class = "spatial_spur_test")
}

print.spatial_spur_test <- function(x, ...) {
  stat_name <- if (startsWith(x$test, "i1")) "LFUR" else "LFST"
  cat("Spatial ", toupper(x$test), " Test (q = ", x$simulation$q, ", backend = rust)\n", sep = "")
  cat(sprintf("  %s = %.4f, p-value = %.4f\n", stat_name, x$lr, x$pvalue))
  cat(sprintf("  CVs (1%%, 5%%, 10%%): %.4f, %.4f, %.4f\n", x$cvalue[1L], x$cvalue[2L], x$cvalue[3L]))
  cat(sprintf("  Calibration: %s | Tuning: %s\n", x$calibration_status, x$tuning_status))
  invisible(x)
}

summary.spatial_spur_test <- function(object, ...) {
  print(object, ...)
}

spurtest <- function(formula, data, test, lon = NULL, lat = NULL, coords_euclidean = NULL,
                     q = 15, nrep = NULL, nrep_tune = NULL, seed = 42, backend = NULL,
                     nthreads = NULL, draws = NULL, tuning_draws = NULL, design = NULL,
                     cluster = NULL) {
  test <- match.arg(test, c("i0", "i1", "i0resid", "i1resid"))
  .require_data_frame(data)
  execution <- .execution(backend, nthreads)
  residual <- endsWith(test, "resid")
  if (residual) {
    fit <- if (!is.null(design)) {
      .explicit_design(formula, design, data)
    } else {
      .spur_fit(formula, data, require_full_rank = FALSE)
    }
    sample <- fit$sample
    row_idx <- fit$row_idx
    y <- fit$y
  } else {
    if (!is.null(design)) {
      stop("design is only supported for residual tests (i0resid, i1resid)", call. = FALSE)
    }
    sample <- data
    row_idx <- seq_len(nrow(data))
    y <- .response(sample, .levels_name(formula))
  }
  sites <- .spur_sites(data, sample, row_idx, lon, lat, coords_euclidean, cluster)
  n_sites <- nrow(sites$coords)
  q <- .integer_option(q, "q", 2, n_sites - 1L)
  sim <- .draw_blocks(q, nrep, nrep_tune, seed, draws, tuning_draws, TRUE, execution$rng_id)
  y_mat <- matrix(y, ncol = 1L)
  latlong <- !is.null(lon)
  cluster_id <- if (is.null(sites$group)) NULL else as.integer(sites$group - 1L)
  out <- .handle_native_result(switch(test,
    i0 = .Call(wrap__rust_run_spur_i0, sites$coords, latlong, y_mat, as.integer(q),
               sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
               execution$nthreads_requested, cluster_id),
    i1 = .Call(wrap__rust_run_spur_i1, sites$coords, latlong, y_mat, as.integer(q),
               sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
               execution$nthreads_requested, cluster_id),
    i0resid = .Call(wrap__rust_run_spur_i0_resid, sites$coords, latlong, y_mat, fit$x, as.integer(q),
                    sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
                    execution$nthreads_requested, cluster_id),
    i1resid = .Call(wrap__rust_run_spur_i1_resid, sites$coords, latlong, y_mat, fit$x, as.integer(q),
                    sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
                    execution$nthreads_requested, cluster_id)))
  res <- .diagnostic(out, test, rownames(sample), sim$simulation, latlong, execution,
                     n_sites = n_sites, sites = sites$ids)
  .warn_spur_inference(q, sim$simulation$inference_draws, setNames(list(res), test))
  res
}

spurtest_i0 <- function(formula, data, ...) spurtest(formula, data, "i0", ...)
spurtest_i1 <- function(formula, data, ...) spurtest(formula, data, "i1", ...)
spurtest_i0resid <- function(formula, data, ...) spurtest(formula, data, "i0resid", ...)
spurtest_i1resid <- function(formula, data, ...) spurtest(formula, data, "i1resid", ...)

spurhalflife <- function(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
                         q = 15, nrep = NULL, level = 95, normdist = FALSE, seed = 42,
                         backend = NULL, nthreads = NULL, draws = NULL, cluster = NULL) {
  .require_data_frame(data)
  normdist <- .scalar_logical(normdist, "normdist")
  execution <- .execution(backend, nthreads)
  level <- .scalar_double(level, "level", gt = 0, lt = 100)
  geographic <- !is.null(lon)
  sites <- .spur_sites(data, data, seq_len(nrow(data)), lon, lat, coords_euclidean, cluster)
  n_sites <- nrow(sites$coords)
  q <- .integer_option(q, "q", 2, min(100L, n_sites - 1L))
  y <- .response(data, .levels_name(formula))
  sim <- .draw_blocks(q, nrep, NULL, seed, draws, NULL, FALSE, execution$rng_id)
  cluster_id <- if (is.null(sites$group)) NULL else as.integer(sites$group - 1L)
  out <- .handle_native_result(.Call(wrap__rust_run_spur_halflife,
    sites$coords, geographic, y, as.integer(q), sim$nrep, sim$seed, sim$draws,
    level / 100, normdist, execution$nthreads_requested, cluster_id))
  .warn_spur_inference(q, sim$simulation$inference_draws, level = level,
                       all_directions = out$all_directions, advisories = out$advisories)
  colnames(out$components) <- c("lower", "upper")
  metadata <- list(level = level, normdist = normdist, normalization = "sample diameter",
    simulation = sim$simulation, observations = rownames(data), sites = sites$ids,
    n_obs = nrow(data), n_sites = n_sites, backend = "rust", execution = execution)
  if (is.null(metadata$observations)) metadata$observations <- NULL
  out[names(metadata)] <- metadata
  structure(out, class = "spatial_spur_halflife")
}

print.spatial_spur_halflife <- function(x, ...) {
  units <- if (x$normdist) "sample diameters" else x$distance_units
  cat(x$level, "% spatial half-life detected numerical confidence set (", units,
      "; status = ", x$status, ")\n", sep = "")
  if (length(x$component_details)) {
    for (comp in x$component_details) {
      lo <- if (x$normdist) comp$h_lo_norm else comp$h_lo_phys
      hi <- if (x$normdist) comp$h_hi_norm else comp$h_hi_phys
      lbr <- if (isTRUE(comp$lower_closed)) "[" else "("
      rbr <- if (isTRUE(comp$upper_closed)) "]" else ")"
      cat(sprintf("%s%.6g, %.6g%s\n", lbr, lo, hi, rbr))
    }
  } else if (nrow(x$components) > 0L) {
    print(x$components, ...)
  } else {
    cat("Empty confidence set\n")
  }
  if ("endpoint_resolution_limit" %in% x$advisories) {
    cat("Note: Numeric bracket reaches an extreme boundary where the exact endpoint null was rejected.\n")
  }
  invisible(x)
}

spurhalflife_point <- function(formula, data, h0, lon = NULL, lat = NULL, coords_euclidean = NULL,
                               q = 15, nrep = NULL, level = 95, normdist = FALSE, seed = 42,
                               backend = NULL, nthreads = NULL, draws = NULL, cluster = NULL) {
  .require_data_frame(data)
  normdist <- .scalar_logical(normdist, "normdist")
  if (!is.numeric(h0) || is.logical(h0) || length(h0) != 1L || is.na(h0) || h0 < 0) {
    stop("h0 must be a non-negative real scalar in [0, Inf]", call. = FALSE)
  }
  execution <- .execution(backend, nthreads)
  level <- .scalar_double(level, "level", gt = 0, lt = 100)
  geographic <- !is.null(lon)
  sites <- .spur_sites(data, data, seq_len(nrow(data)), lon, lat, coords_euclidean, cluster)
  n_sites <- nrow(sites$coords)
  q <- .integer_option(q, "q", 2, min(100L, n_sites - 1L))
  y <- .response(data, .levels_name(formula))
  sim <- .draw_blocks(q, nrep, NULL, seed, draws, NULL, FALSE, execution$rng_id)
  cluster_id <- if (is.null(sites$group)) NULL else as.integer(sites$group - 1L)
  out <- .handle_native_result(.Call(wrap__rust_run_spur_halflife_point,
    sites$coords, geographic, y, as.integer(q), sim$nrep, sim$seed, sim$draws,
    as.double(h0), normdist, level / 100, execution$nthreads_requested, cluster_id))
  metadata <- list(level = level, normdist = normdist, simulation = sim$simulation,
    observations = rownames(data), sites = sites$ids, n_obs = nrow(data),
    n_sites = n_sites, backend = "rust", execution = execution)
  if (is.null(metadata$observations)) metadata$observations <- NULL
  out[names(metadata)] <- metadata
  structure(out, class = "spatial_spur_halflife_point")
}

print.spatial_spur_halflife_point <- function(x, ...) {
  h0_val <- if (x$normdist) x$h0_norm else x$h0_phys
  units <- if (x$normdist) "sample diameters" else x$distance_units
  cat(sprintf("Spatial half-life point test (h0 = %.6g %s): p = %.4f, accepted = %s (level = %g%%)\n",
              h0_val, units, x$pvalue, x$accepted, x$level))
  invisible(x)
}

.transform_inputs <- function(formula, data) {
  if (inherits(formula, "formula") ||
      (is.character(formula) && length(formula) == 1L && grepl("~", formula, fixed = TRUE))) {
    f <- tryCatch(stats::as.formula(formula), error = function(e) {
      stop("Invalid SPUR transformation formula: ", conditionMessage(e), call. = FALSE)
    })
    if (.has_offset(f, data)) {
      stop("SPUR transformation does not support offsets", call. = FALSE)
    }
    tt <- stats::terms(f, data = data)
    mf <- stats::model.frame(tt, data = data, na.action = stats::na.omit, drop.unused.levels = TRUE)
    y <- NULL
    if (attr(tt, "response") == 1L) {
      resp <- stats::model.response(mf)
      lhs_name <- paste(deparse(f[[2L]]), collapse = "")
      if (!is.numeric(resp) || !is.null(dim(resp))) {
        stop("Response '", lhs_name, "' must be numeric", call. = FALSE)
      }
      y <- matrix(as.double(resp), ncol = 1L, dimnames = list(NULL, lhs_name))
    }
    rhs_terms <- stats::delete.response(tt)
    if (length(attr(rhs_terms, "term.labels")) > 0L) {
      mm <- stats::model.matrix(rhs_terms, data = mf)
      assign_vec <- attr(mm, "assign")
      keep <- if (is.null(assign_vec)) colnames(mm) != "(Intercept)" else assign_vec != 0L
      mm <- mm[, keep, drop = FALSE]
      if (ncol(mm) > 0L && is.null(colnames(mm))) stop("Transform design columns must have names", call. = FALSE)
      if (ncol(mm) > 0L && (!is.double(mm) || is.object(mm))) {
        numeric_mm <- matrix(NA_real_, nrow(mm), ncol(mm), dimnames = dimnames(mm))
        for (j in seq_len(ncol(mm))) numeric_mm[, j] <- as.double(mm[, j])
        mm <- numeric_mm
      }
      y <- cbind(y, mm)
    }
    if (is.null(y) || ncol(y) == 0L) {
      stop("Supply at least one response variable to transform", call. = FALSE)
    }
    if (anyDuplicated(colnames(y))) {
      stop("Supply distinct response columns", call. = FALSE)
    }
    rownames(y) <- rownames(mf)
    return(y)
  }
  columns <- formula
  if (!is.character(columns) || length(columns) == 0L || anyNA(columns) ||
      any(!nzchar(columns)) || anyDuplicated(columns)) {
    stop("Supply distinct response columns", call. = FALSE)
  }
  values <- lapply(columns, function(name) {
    v <- data[[name]]
    if (!is.numeric(v) || !is.null(dim(v))) {
      stop("Response '", name, "' must name a numeric column", call. = FALSE)
    }
    as.double(v)
  })
  y <- do.call(cbind, values)
  dimnames(y) <- list(rownames(data), columns)
  y
}

spurtransform <- function(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
                          prefix = "h_", transformation = "lbmgls", radius = NULL,
                          clustvar = NULL, backend = NULL, nthreads = NULL, replace = FALSE) {
  .require_data_frame(data)
  replace <- .scalar_logical(replace, "replace")
  execution <- .execution(backend, nthreads)
  if (!is.character(prefix) || length(prefix) != 1L || is.na(prefix) || !nzchar(prefix)) {
    stop("Supply distinct response columns and a nonempty output prefix", call. = FALSE)
  }
  transformation <- match.arg(transformation, c("lbmgls", "nn", "iso", "cluster"))
  if ((transformation == "iso") != !is.null(radius)) {
    stop("Supply radius only for the ISO transformation", call. = FALSE)
  }
  if ((transformation == "cluster") != !is.null(clustvar)) {
    stop("Supply clustvar only for the cluster transformation", call. = FALSE)
  }
  if (!is.null(clustvar)) {
    if (!is.character(clustvar) || length(clustvar) != 1L || is.na(clustvar) || !nzchar(clustvar)) {
      stop("clustvar must be a single column name", call. = FALSE)
    }
    if (!is.null(lon) || !is.null(lat) || !is.null(coords_euclidean)) {
      stop("Do not supply spatial coordinates for the cluster transformation", call. = FALSE)
    }
  }
  if (!is.null(radius)) radius <- .scalar_double(radius, "radius", gt = 0)

  geographic <- !is.null(lon) && is.null(clustvar)
  if (is.null(clustvar)) {
    coord_cols <- .coordinate_columns(lon, lat, coords_euclidean)
    spatial_mask <- .complete_coordinate_mask(data, coord_cols)
    min_rows <- 2L
    sample_error <- "SPUR transformation requires at least 2 complete observations"
  } else {
    labels <- data[[clustvar]]
    if (is.null(labels) || !is.null(dim(labels))) {
      stop("clustvar must name a column of site labels", call. = FALSE)
    }
    spatial_mask <- !is.na(labels)
    min_rows <- 1L
    sample_error <- "Cluster transformation requires at least 1 complete observation"
  }
  if (sum(spatial_mask) < min_rows) stop(sample_error, call. = FALSE)

  spatial_rows <- which(spatial_mask)
  sample <- data[spatial_rows, , drop = FALSE]
  y_all <- .transform_inputs(formula, sample)
  outputs <- paste0(prefix, colnames(y_all))
  if (!replace && any(outputs %in% names(data))) {
    stop("The requested output columns already exist", call. = FALSE)
  }
  if (any(is.infinite(y_all))) {
    stop("Response contains non-finite values", call. = FALSE)
  }
  y <- y_all[stats::complete.cases(y_all), , drop = FALSE]
  rows <- spatial_rows[match(rownames(y), rownames(sample))]
  n_obs <- length(rows)
  if (n_obs < min_rows) stop(sample_error, call. = FALSE)

  coords <- groups <- NULL
  if (is.null(clustvar)) {
    coords <- .read_coordinates(data[rows, , drop = FALSE], coord_cols, geographic)
  } else {
    kept_labels <- labels[rows]
    groups <- match(kept_labels, unique(kept_labels)) - 1L
  }
  tr_res <- .handle_native_result(.Call(wrap__rust_run_spur_transform, transformation, n_obs,
    y, coords, geographic, radius, groups, execution$nthreads_requested))
  out_mat <- matrix(NA_real_, nrow = nrow(data), ncol = length(outputs))
  out_mat[rows, ] <- tr_res$transformed
  data[outputs] <- as.data.frame(out_mat)
  isolated_rows <- rows[tr_res$isolated_rows]
  attr(data, "spatial_spur") <- list(
    transformation = transformation,
    whitening_rank = tr_res$whitening_rank,
    isolated_rows = isolated_rows,
    isolated_count = length(isolated_rows),
    n_obs = n_obs,
    n_excluded = nrow(data) - n_obs,
    distance_units = if (!is.null(tr_res$distance_units)) tr_res$distance_units else if (geographic) "meters" else "input_units",
    execution = execution
  )
  data
}

spur <- function(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
                 q = 15, nrep = NULL, nrep_tune = NULL, seed = 42, avc = 0.03,
                 uncond = FALSE, cvs = FALSE, backend = NULL, nthreads = NULL,
                 draws = NULL, tuning_draws = NULL, method = "auto", large_n_seed = 1) {
  .require_data_frame(data)
  uncond <- .scalar_logical(uncond, "uncond")
  cvs <- .scalar_logical(cvs, "cvs")
  avc <- .scalar_double(avc, "avc", gt = 0, lt = 1)
  execution <- .execution(backend, nthreads)
  coord_cols <- .coordinate_columns(lon, lat, coords_euclidean)
  coord_data <- data[.complete_coordinate_mask(data, coord_cols), , drop = FALSE]
  fit <- .spur_fit(formula, coord_data)
  const_cols <- which(apply(fit$x, 2L, function(col) col[1L] != 0 && all(col == col[1L])))
  if (length(const_cols) != 1L || ncol(fit$x) < 2L) {
    stop("The combined SPUR workflow requires one explicit, separable nonzero constant column and at least one slope regressor; refit with an intercept and explicit contrasts",
         call. = FALSE)
  }
  intercept <- const_cols[1L]
  q <- .integer_option(q, "q", 2, nrow(fit$x) - ncol(fit$x))
  numeric_inputs <- cbind(fit$y, fit$x[, -intercept, drop = FALSE])
  geographic <- !is.null(lon)
  coords <- .read_coordinates(fit$sample, coord_cols, geographic)
  sim <- .draw_blocks(q, nrep, nrep_tune, seed, draws, tuning_draws, TRUE, execution$rng_id)
  out <- .handle_native_result(.Call(wrap__rust_run_spur_pipeline, coords, geographic, fit$y, fit$x,
    as.integer(q), sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
    numeric_inputs, execution$nthreads_requested))
  diagnostics <- setNames(lapply(c("i0", "i1", "i0resid", "i1resid"), function(type) {
    .diagnostic(out[[type]], type, rownames(fit$sample), sim$simulation, geographic, execution)
  }), c("i0", "i1", "i0resid", "i1resid"))
  .warn_spur_inference(q, sim$simulation$inference_draws, diagnostics)
  transformed_x <- out$transformed_vars[, -1L, drop = FALSE]
  slope_names <- colnames(fit$x)[-intercept]
  colnames(transformed_x) <- slope_names
  rownames(transformed_x) <- rownames(fit$sample)
  .coefficient_bread(transformed_x, slope_names)
  transformed_fit <- stats::lm.fit(transformed_x, out$transformed_vars[, 1L])
  transformed_fit$x <- transformed_x
  class(transformed_fit) <- "lm"
  levels <- scpc(fit$model, coords = coords, geographic = geographic, avc = avc,
    uncond = uncond, cvs = cvs, backend = backend, nthreads = nthreads,
    method = method, large_n_seed = large_n_seed)
  adjusted <- scpc(transformed_fit, coords = coords, geographic = geographic, avc = avc,
    uncond = uncond, cvs = cvs, backend = backend, nthreads = nthreads,
    method = method, large_n_seed = large_n_seed)
  y_label <- paste(deparse(stats::formula(fit$model)[[2L]]), collapse = "")
  colnames(out$transformed_vars) <- paste0("h_", c(y_label, slope_names))
  rownames(out$transformed_vars) <- rownames(fit$sample)
  structure(
    list(tests = diagnostics, levels = levels, transformed = adjusted,
         transformed_vars = out$transformed_vars,
         whitening_rank = out$whitening_rank,
         n_obs = nrow(fit$sample),
         n_excluded = nrow(data) - nrow(fit$sample),
         observations = rownames(fit$sample)),
    class = "spatial_spur_pipeline"
  )
}

print.spatial_spur_pipeline <- function(x, ...) {
  cat("SPUR Diagnostics (p-values):\n")
  pvals <- vapply(x$tests, function(t) t$pvalue, numeric(1))
  print(pvals, ...)
  cat("\nLevels SCPC:\n")
  print(x$levels, ...)
  cat("\nTransformed (LBM-GLS) SCPC:\n")
  print(x$transformed, ...)
  invisible(x)
}

summary.spatial_spur_pipeline <- function(object, ...) {
  print(object, ...)
}

load_chetty_data <- function() {
  utils::read.csv(system.file("extdata", "chetty.csv", package = "spatialSpur"))
}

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
      if (is.null(nrep_tune)) nrep else .integer_option(nrep_tune, "nrep_tune", 19L)
    } else {
      0L
    }
    return(list(
      draws = NULL,
      tuning_draws = NULL,
      seed = seed,
      nrep = nrep,
      nrep_tune = if (tune) b_tune else NULL,
      simulation = list(q = q, requested_draws = nrep,
                        inference_draws = nrep, tuning_draws = b_tune,
                        seed = seed, rng_id = rng_id)
    ))
  }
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
    tuning_draws <- NULL
    b_tune <- 0L
  }
  list(
    draws = draws,
    tuning_draws = tuning_draws,
    seed = NULL,
    nrep = nrep,
    nrep_tune = if (tune) b_tune else NULL,
    simulation = list(q = q, requested_draws = nrep,
                      inference_draws = nrep, tuning_draws = b_tune,
                      seed = NULL, rng_id = NULL)
  )
}

.complete_coordinate_data <- function(data, lon, lat, coords_euclidean) {
  cols <- .coordinate_columns(lon, lat, coords_euclidean)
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
  data[keep, , drop = FALSE]
}

.spur_coords <- function(data, lon, lat, coords_euclidean) {
  .read_coordinates(data, .coordinate_columns(lon, lat, coords_euclidean), !is.null(lon))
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

.spur_fit <- function(formula, data) {
  .require_data_frame(data)
  formula <- stats::as.formula(formula)
  if (.has_offset(formula, data)) stop("SPUR does not support a regression offset", call. = FALSE)
  model <- stats::lm(formula, data = data, x = TRUE, y = TRUE, na.action = stats::na.omit)
  x <- .real_matrix(model$x, "Fitted design")
  if (!is.numeric(model$y) || !is.null(dim(model$y)) || any(!is.finite(model$y))) {
    stop("SPUR requires one finite numeric response", call. = FALSE)
  }
  .coefficient_bread(x, colnames(x))
  list(model = model, x = x, y = as.double(model$y),
       sample = data[match(rownames(x), rownames(data)), , drop = FALSE])
}

.diagnostic <- function(out, type, rows, simulation, longitude, execution) {
  out$test <- type
  out$observations <- rows
  out$n_obs <- length(rows)
  out$n_sites <- length(rows)
  out$coordinate_units <- if (longitude) "meters" else "coordinate units"
  out$normalization <- "sample diameter"
  out$statistic_normalization <- "unit_trace"
  out$simulation <- simulation
  out$execution <- execution
  out$backend <- "rust"
  structure(out, class = "spatial_spur_test")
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
                     nthreads = NULL, draws = NULL, tuning_draws = NULL) {
  test <- match.arg(test, c("i0", "i1", "i0resid", "i1resid"))
  .require_data_frame(data)
  execution <- .execution(backend, nthreads)
  residual <- endsWith(test, "resid")
  if (residual) {
    fit <- .spur_fit(formula, data)
    sample <- fit$sample
    y <- fit$y
  } else {
    sample <- data
    y <- .response(sample, .levels_name(formula))
  }
  coords <- .spur_coords(sample, lon, lat, coords_euclidean)
  q <- .integer_option(q, "q", 2, nrow(sample) - if (residual) ncol(fit$x) else 1L)
  sim <- .draw_blocks(q, nrep, nrep_tune, seed, draws, tuning_draws, TRUE, execution$rng_id)
  y_mat <- matrix(y, ncol = 1L)
  latlong <- !is.null(lon)
  out <- .handle_native_result(switch(test,
    i0 = .Call(wrap__rust_run_spur_i0, coords, latlong, y_mat, as.integer(q),
               sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
               execution$nthreads_requested),
    i1 = .Call(wrap__rust_run_spur_i1, coords, latlong, y_mat, as.integer(q),
               sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
               execution$nthreads_requested),
    i0resid = .Call(wrap__rust_run_spur_i0_resid, coords, latlong, y_mat, fit$x, as.integer(q),
                    sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
                    execution$nthreads_requested),
    i1resid = .Call(wrap__rust_run_spur_i1_resid, coords, latlong, y_mat, fit$x, as.integer(q),
                    sim$nrep, sim$nrep_tune, sim$seed, sim$draws, sim$tuning_draws,
                    execution$nthreads_requested)))
  res <- .diagnostic(out, test, rownames(sample), sim$simulation, latlong, execution)
  .warn_spur_inference(q, sim$simulation$inference_draws, setNames(list(res), test))
  res
}

spurtest_i0 <- function(formula, data, ...) spurtest(formula, data, "i0", ...)
spurtest_i1 <- function(formula, data, ...) spurtest(formula, data, "i1", ...)
spurtest_i0resid <- function(formula, data, ...) spurtest(formula, data, "i0resid", ...)
spurtest_i1resid <- function(formula, data, ...) spurtest(formula, data, "i1resid", ...)

spurhalflife <- function(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
                         q = 15, nrep = NULL, level = 95, normdist = FALSE, seed = 42,
                         backend = NULL, nthreads = NULL, draws = NULL) {
  .require_data_frame(data)
  normdist <- .scalar_logical(normdist, "normdist")
  execution <- .execution(backend, nthreads)
  q <- .integer_option(q, "q", 2, min(100L, nrow(data) - 1L))
  level <- .scalar_double(level, "level", gt = 0, lt = 100)
  geographic <- !is.null(lon)
  coords <- .spur_coords(data, lon, lat, coords_euclidean)
  y <- .response(data, .levels_name(formula))
  sim <- .draw_blocks(q, nrep, NULL, seed, draws, NULL, FALSE, execution$rng_id)
  out <- .handle_native_result(.Call(wrap__rust_run_spur_halflife,
    coords, geographic, y, as.integer(q), sim$nrep, sim$seed, sim$draws,
    level / 100, execution$nthreads_requested))
  .warn_spur_inference(q, sim$simulation$inference_draws, level = level,
                       all_directions = out$all_directions, advisories = out$advisories)
  divisor <- if (normdist) 1 else out$max_dist
  out$components <- out$components * divisor
  colnames(out$components) <- c("lower", "upper")
  out$hl_ci_lower <- out$hl_ci_lower * divisor
  out$hl_ci_upper <- out$hl_ci_upper * divisor
  out$hl_grid_ho <- out$hl_grid_ho * divisor
  out$level <- level
  out$normdist <- normdist
  out$distance_units <- if (geographic) "meters" else "coordinate units"
  out$normalization <- "sample diameter"
  out$simulation <- sim$simulation
  out$observations <- rownames(data)
  out$n_obs <- nrow(data)
  out$n_sites <- nrow(data)
  out$backend <- "rust"
  out$execution <- execution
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
                               backend = NULL, nthreads = NULL, draws = NULL) {
  .require_data_frame(data)
  normdist <- .scalar_logical(normdist, "normdist")
  if (!is.numeric(h0) || is.logical(h0) || length(h0) != 1L || is.na(h0) || h0 < 0) {
    stop("h0 must be a non-negative real scalar in [0, Inf]", call. = FALSE)
  }
  execution <- .execution(backend, nthreads)
  q <- .integer_option(q, "q", 2, min(100L, nrow(data) - 1L))
  level <- .scalar_double(level, "level", gt = 0, lt = 100)
  geographic <- !is.null(lon)
  coords <- .spur_coords(data, lon, lat, coords_euclidean)
  y <- .response(data, .levels_name(formula))
  sim <- .draw_blocks(q, nrep, NULL, seed, draws, NULL, FALSE, execution$rng_id)
  out <- .handle_native_result(.Call(wrap__rust_run_spur_halflife_point,
    coords, geographic, y, as.integer(q), sim$nrep, sim$seed, sim$draws,
    as.double(h0), normdist, level / 100, execution$nthreads_requested))
  out$level <- level
  out$normdist <- normdist
  out$distance_units <- if (geographic) "meters" else "coordinate units"
  out$simulation <- sim$simulation
  out$observations <- rownames(data)
  out$backend <- "rust"
  out$execution <- execution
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
    mf <- stats::model.frame(tt, data = data, na.action = stats::na.pass)
    columns <- character()
    cols <- list()
    if (attr(tt, "response") == 1L) {
      resp <- stats::model.response(mf)
      if (!is.numeric(resp) || !is.null(dim(resp))) {
        lhs_name <- paste(deparse(f[[2L]]), collapse = "")
        stop("Response '", lhs_name, "' must be numeric", call. = FALSE)
      }
      lhs_name <- paste(deparse(f[[2L]]), collapse = "")
      columns <- c(columns, lhs_name)
      cols[[lhs_name]] <- as.double(resp)
    }
    rhs_terms <- stats::delete.response(tt)
    if (length(attr(rhs_terms, "term.labels")) > 0L) {
      mm <- stats::model.matrix(rhs_terms, data = mf)
      assign_vec <- attr(mm, "assign")
      keep <- if (is.null(assign_vec)) colnames(mm) != "(Intercept)" else assign_vec != 0L
      mm <- mm[, keep, drop = FALSE]
      for (j in seq_len(ncol(mm))) {
        lbl <- colnames(mm)[j]
        columns <- c(columns, lbl)
        cols[[lbl]] <- as.double(mm[, j])
      }
    }
    if (length(columns) == 0L) {
      stop("Supply at least one response variable to transform", call. = FALSE)
    }
    if (anyDuplicated(columns)) {
      stop("Supply distinct response columns", call. = FALSE)
    }
    y <- do.call(cbind, cols)
    colnames(y) <- columns
    return(list(columns = columns, y = y))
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
  colnames(y) <- columns
  list(columns = columns, y = y)
}

spurtransform <- function(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
                          prefix = "h_", transformation = "lbmgls", radius = NULL,
                          clustvar = NULL, backend = NULL, nthreads = NULL, replace = FALSE) {
  .require_data_frame(data)
  replace <- .scalar_logical(replace, "replace")
  execution <- .execution(backend, nthreads)
  parsed <- .transform_inputs(formula, data)
  columns <- parsed$columns
  y_all <- parsed$y
  if (!is.character(prefix) || length(prefix) != 1L || is.na(prefix) || !nzchar(prefix)) {
    stop("Supply distinct response columns and a nonempty output prefix", call. = FALSE)
  }
  outputs <- paste0(prefix, columns)
  if (!replace && any(outputs %in% names(data))) {
    stop("The requested output columns already exist", call. = FALSE)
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
  if (any(is.infinite(y_all))) {
    stop("Response contains non-finite values", call. = FALSE)
  }
  complete <- apply(!is.na(y_all), 1L, all)
  coords <- groups <- NULL
  geographic <- !is.null(lon) && is.null(clustvar)
  if (is.null(clustvar)) {
    coord_cols <- .coordinate_columns(lon, lat, coords_euclidean)
    coord_vecs <- lapply(coord_cols, function(name) {
      col <- data[[name]]
      if (!is.numeric(col) || !is.null(dim(col))) {
        stop("Coordinate column '", name, "' must be numeric", call. = FALSE)
      }
      vals <- as.double(col)
      if (any(is.infinite(vals))) {
        stop("Coordinate column '", name, "' contains non-finite values", call. = FALSE)
      }
      vals
    })
    for (v in coord_vecs) complete <- complete & !is.na(v)
    if (sum(complete) < 2L) {
      stop("SPUR transformation requires at least 2 complete observations", call. = FALSE)
    }
    coords <- .canonical_coordinates(
      do.call(cbind, lapply(coord_vecs, function(v) v[complete])),
      geographic
    )
  } else {
    labels <- data[[clustvar]]
    if (is.null(labels)) {
      stop("clustvar must name a column of site labels", call. = FALSE)
    }
    complete <- complete & !is.na(labels)
    if (sum(complete) < 1L) {
      stop("Cluster transformation requires at least 1 complete observation", call. = FALSE)
    }
    kept_labels <- labels[complete]
    groups <- match(kept_labels, unique(kept_labels)) - 1L
  }
  y <- y_all[complete, , drop = FALSE]
  tr_res <- .handle_native_result(.Call(wrap__rust_run_spur_transform, transformation, sum(complete),
    y, coords, geographic, radius, groups, execution$nthreads_requested))
  out_mat <- matrix(NA_real_, nrow = nrow(data), ncol = length(columns))
  out_mat[complete, ] <- tr_res$transformed
  data[outputs] <- as.data.frame(out_mat)
  isolated_rows <- which(complete)[tr_res$isolated_rows]
  attr(data, "spatial_spur") <- list(
    transformation = transformation,
    whitening_rank = tr_res$whitening_rank,
    isolated_rows = isolated_rows,
    isolated_count = length(isolated_rows),
    n_obs = sum(complete),
    n_excluded = nrow(data) - sum(complete),
    distance_units = if (geographic) "meters" else "coordinate units",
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
  coord_data <- .complete_coordinate_data(data, lon, lat, coords_euclidean)
  fit <- .spur_fit(formula, coord_data)
  const_cols <- which(apply(fit$x, 2L, function(col) col[1L] != 0 && all(col == col[1L])))
  if (length(const_cols) != 1L || ncol(fit$x) < 2L) {
    stop("The combined SPUR workflow requires one explicit, separable nonzero constant column and at least one slope regressor; refit with an intercept and explicit contrasts",
         call. = FALSE)
  }
  intercept <- const_cols[1L]
  q <- .integer_option(q, "q", 2, nrow(fit$x) - ncol(fit$x))
  numeric_inputs <- cbind(fit$y, fit$x[, -intercept, drop = FALSE])
  coords <- .spur_coords(fit$sample, lon, lat, coords_euclidean)
  geographic <- !is.null(lon)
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

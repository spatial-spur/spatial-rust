# Spatial coefficient variability testing (`svptest`) and scale estimation (`svpscale`).

.resolve_svp_parm <- function(coef_names, parm) {
  if (is.null(parm)) {
    return(seq_along(coef_names))
  }
  if (is.character(parm)) {
    if (!length(parm) || anyNA(parm)) {
      stop("parm must name valid fitted coefficients", call. = FALSE)
    }
    idx <- match(parm, coef_names)
    if (anyNA(idx)) {
      stop("Unknown coefficient in parm: ", paste(parm[is.na(idx)], collapse = ", "), call. = FALSE)
    }
    return(idx)
  }
  if (is.numeric(parm) && !is.logical(parm)) {
    if (!length(parm) || anyNA(parm) || any(parm != trunc(parm)) ||
        any(parm < 1L) || any(parm > length(coef_names))) {
      stop("Coefficient index in parm out of range", call. = FALSE)
    }
    return(as.integer(parm))
  }
  stop("parm must be coefficient names or 1-based integer indices", call. = FALSE)
}

.prepare_svp_inputs <- function(model, data, lon, lat, coords_euclidean, coords,
                                geographic, units, cluster, row_id, parm,
                                method, large_n_seed, landmarks, landmark_samples) {
  geographic <- .scalar_logical(geographic, "geographic")
  landmarks_val <- .integer_option(landmarks, "landmarks", 3)
  samples_val <- .integer_option(landmark_samples, "landmark_samples", 1)
  fit <- .fitted_model(model)
  idx <- .resolve_svp_parm(names(fit$estimates), parm)
  coef_names <- names(fit$estimates)[idx]

  rows <- fit$rows
  if (is.null(coords)) {
    if (!is.null(coords_euclidean) && geographic) {
      stop("Do not set geographic = TRUE with Euclidean coordinates", call. = FALSE)
    }
    columns <- .coordinate_columns(lon, lat, coords_euclidean)
    cluster_column <- is.character(cluster) && length(cluster) == 1L
    aligned <- .match_frame(fit, data, row_id, c(columns, if (cluster_column) cluster))
    rows <- aligned$rows
    geographic <- !is.null(lon)
    coords <- .read_coordinates(aligned$data, columns, geographic)
    if (cluster_column) {
      if (!cluster %in% names(aligned$data)) {
        stop("Spatial cluster column '", cluster, "' is missing", call. = FALSE)
      }
      cluster <- aligned$data[[cluster]]
    }
  } else {
    if (!all(vapply(list(data, lon, lat, coords_euclidean, row_id), is.null, logical(1)))) {
      stop("With explicit coords, supply coordinates and labels in fitted row order", call. = FALSE)
    }
    coords <- .canonical_coordinates(coords, geographic)
  }
  sites <- .make_sites(coords, rows, cluster)
  if (identical(method, "approx")) method <- "nystrom"
  method <- match.arg(method, c("auto", "exact", "nystrom"))
  if (method == "auto") method <- if (nrow(sites$coords) >= 4500L) "nystrom" else "exact"
  approximate <- method == "nystrom"
  seed <- if (approximate) .uint32_option(large_n_seed, "large_n_seed") else NULL
  if (approximate) landmarks_val <- min(landmarks_val, nrow(sites$coords))

  obs_scores <- .real_matrix(fit$scores[, idx, drop = FALSE], "Fitted scores")
  if (is.null(sites$group)) {
    site_scores <- obs_scores
  } else {
    site_scores <- matrix(0, nrow = nrow(sites$coords), ncol = length(idx))
    for (c in seq_along(idx)) {
      site_scores[, c] <- rowsum(obs_scores[, c], sites$group, reorder = FALSE)[, 1L]
    }
  }
  directions <- fit$direction[, idx, drop = FALSE]
  dir_sq_sums <- as.double(colSums(directions * directions))

  list(
    fit = fit,
    estimator = if (is.null(fit$z)) "ols" else "2sls",
    sites = sites,
    rows = rows,
    geographic = geographic,
    coef_names = coef_names,
    site_scores = site_scores,
    dir_sq_sums = dir_sq_sums,
    method = method,
    seed = seed,
    landmarks = landmarks_val,
    samples = samples_val,
    units = if (is.null(units)) {
      if (geographic) "meters" else "coordinate units"
    } else units
  )
}

svptest <- function(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
                    cluster = NULL, parm = NULL, avc = 0.01, q = NULL, alpha = 0.05,
                    method = "auto", large_n_seed = 1, landmarks = 1000L,
                    landmark_samples = 20L, cv_tolerance = 1e-5, backend = NULL,
                    nthreads = NULL, coords = NULL, geographic = FALSE,
                    row_id = NULL, units = NULL) {
  execution <- .execution(backend, nthreads)
  avc <- .scalar_double(avc, "avc", gt = 0, lt = 1)
  alpha <- .scalar_double(alpha, "alpha", gt = 0, lt = 1)
  cv_tolerance <- .scalar_double(cv_tolerance, "cv_tolerance", gt = 0)
  q_val <- if (is.null(q)) NULL else .integer_option(q, "q", 2)

  prep <- .prepare_svp_inputs(model, data, lon, lat, coords_euclidean, coords,
                              geographic, units, cluster, row_id, parm,
                              method, large_n_seed, landmarks, landmark_samples)
  out <- .handle_native_result(.Call(wrap__rust_run_svp_test,
    prep$sites$coords, prep$geographic, prep$site_scores, avc, q_val, alpha,
    cv_tolerance, prep$method, prep$seed, as.integer(prep$landmarks),
    as.integer(prep$samples), execution$nthreads_requested))

  stats_df <- data.frame(
    statistic = out$statistic,
    pvalue = out$pvalue,
    cv_10 = rep(out$cv_10, length(prep$coef_names)),
    cv_05 = rep(out$cv_05, length(prep$coef_names)),
    cv_01 = rep(out$cv_01, length(prep$coef_names)),
    reject_05 = out$reject_05,
    row.names = prep$coef_names,
    stringsAsFactors = FALSE
  )
  q_k50 <- if (length(out$q_kappa_50) == length(out$q_candidates)) {
    out$q_kappa_50
  } else {
    rep(NA_real_, length(out$q_candidates))
  }
  q_search <- data.frame(q = out$q_candidates, kappa_50 = q_k50)
  structure(c(out, list(
    coef_names = prep$coef_names,
    stats = stats_df,
    q_search = q_search,
    estimator = prep$estimator,
    method = prep$method,
    avc = avc,
    cv_tolerance = cv_tolerance,
    observations = prep$rows,
    sites = prep$sites$ids,
    site_membership = if (is.null(prep$sites$group)) seq_along(prep$rows) else prep$sites$group,
    n_obs = length(prep$rows),
    n_sites = length(prep$sites$ids),
    coordinates = prep$sites$coords,
    coordinate_units = prep$units,
    execution = execution,
    backend = "rust"
  )), class = "spatial_svp_test")
}

svpscale <- function(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
                     cluster = NULL, parm = NULL, avc = 0.01, q = NULL,
                     reference_distance = NULL, seed = 42, nrep = 100000L,
                     max_iter = 200L, multipliers = NULL, method = "auto",
                     large_n_seed = 1, landmarks = 1000L, landmark_samples = 20L,
                     backend = NULL, nthreads = NULL, coords = NULL,
                     geographic = FALSE, row_id = NULL, units = NULL) {
  execution <- .execution(backend, nthreads)
  avc <- .scalar_double(avc, "avc", gt = 0, lt = 1)
  seed_val <- .uint32_option(seed, "seed")
  nrep_val <- .integer_option(nrep, "nrep", 1)
  max_iter_val <- .integer_option(max_iter, "max_iter", 1)
  ref_dist <- if (is.null(reference_distance)) NULL else {
    .scalar_double(reference_distance, "reference_distance", gt = 0)
  }
  q_val <- if (is.null(q)) NULL else .integer_option(q, "q", 2)

  prep <- .prepare_svp_inputs(model, data, lon, lat, coords_euclidean, coords,
                              geographic, units, cluster, row_id, parm,
                              method, large_n_seed, landmarks, landmark_samples)

  mult_vec <- NULL
  if (inherits(multipliers, "spatial_svp_scale")) {
    if (abs(multipliers$avc - avc) > 1e-12) {
      stop("Supplied spatial_svp_scale object has avc = ", multipliers$avc,
           ", expected avc = ", avc, call. = FALSE)
    }
    if (is.null(q_val)) {
      q_val <- as.integer(multipliers$q)
    } else if (!identical(as.integer(q_val), as.integer(multipliers$q))) {
      stop("Supplied spatial_svp_scale object has q = ", multipliers$q,
           ", expected q = ", q_val, call. = FALSE)
    }
    mult_vec <- as.double(multipliers$multipliers)
  } else if (!is.null(multipliers)) {
    if (!is.numeric(multipliers) || is.logical(multipliers)) {
      stop("multipliers must be a numeric vector or spatial_svp_scale result", call. = FALSE)
    }
    mult_vec <- as.double(multipliers)
  }

  out <- .handle_native_result(.Call(wrap__rust_run_svp_scale,
    prep$sites$coords, prep$geographic, prep$site_scores, prep$dir_sq_sums,
    avc, q_val, ref_dist, seed_val, as.integer(nrep_val), as.integer(max_iter_val),
    mult_vec, prep$method, prep$seed, as.integer(prep$landmarks),
    as.integer(prep$samples), execution$nthreads_requested))

  if (!isTRUE(out$converged)) {
    warning("svpscale Lagrange multipliers did not reach full convergence tolerance; ",
            "max constraint violation = ", format(out$max_constraint_violation, digits = 4),
            call. = FALSE)
  }

  stats_df <- data.frame(
    kappa_unit = out$kappa_unit,
    kappa_phys = out$kappa_phys,
    sigma_delta_beta = out$sigma_delta_beta,
    psi_hat = out$psi_hat,
    row.names = prep$coef_names,
    stringsAsFactors = FALSE
  )
  structure(c(out, list(
    coef_names = prep$coef_names,
    stats = stats_df,
    estimator = prep$estimator,
    method = prep$method,
    avc = avc,
    observations = prep$rows,
    sites = prep$sites$ids,
    site_membership = if (is.null(prep$sites$group)) seq_along(prep$rows) else prep$sites$group,
    n_obs = length(prep$rows),
    n_sites = length(prep$sites$ids),
    coordinates = prep$sites$coords,
    coordinate_units = prep$units,
    execution = execution,
    backend = "rust"
  )), class = "spatial_svp_scale")
}

print.spatial_svp_test <- function(x, ...) {
  q_label <- if (isTRUE(x$q_auto)) paste0(x$q, " (auto)") else as.character(x$q)
  cat("SVP stability test (", x$estimator, ", ", x$method, "), q = ", q_label,
      ", avc = ", format(x$avc), ", ", x$n_obs, " obs at ", x$n_sites,
      " sites, backend = rust (", x$execution$linalg_provider, ")\n", sep = "")
  print(x$stats, ...)
  invisible(x)
}

summary.spatial_svp_test <- function(object, ...) {
  print.spatial_svp_test(object, ...)
  cat("Diameter:", format(object$diameter), object$distance_units,
      "| Advisories:", if (length(object$advisories)) paste(object$advisories, collapse = ", ") else "none", "\n")
  invisible(object)
}

print.spatial_svp_scale <- function(x, ...) {
  q_label <- if (isTRUE(x$q_auto)) paste0(x$q, " (auto)") else as.character(x$q)
  cat("SVP variation scale (", x$estimator, ", ", x$method, "), q = ", q_label,
      ", avc = ", format(x$avc), ", ref_dist = ", format(x$reference_distance),
      " ", x$distance_units, ", converged = ", x$converged,
      " (iters = ", x$iterations, "), backend = rust (", x$execution$linalg_provider, ")\n", sep = "")
  print(x$stats, ...)
  invisible(x)
}

summary.spatial_svp_scale <- function(object, ...) {
  print.spatial_svp_scale(object, ...)
  cat("Max constraint violation:", format(object$max_constraint_violation, digits = 4),
      "| Diameter:", format(object$diameter), object$distance_units, "\n")
  invisible(object)
}

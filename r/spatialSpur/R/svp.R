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
  } else if (is.numeric(parm) && !is.logical(parm)) {
    if (!length(parm) || anyNA(parm) || any(parm != trunc(parm)) ||
        any(parm < 1L) || any(parm > length(coef_names))) {
      stop("Coefficient index in parm out of range", call. = FALSE)
    }
    idx <- as.integer(parm)
  } else {
    stop("parm must be coefficient names or 1-based integer indices", call. = FALSE)
  }
  if (anyDuplicated(idx)) {
    stop("parm must not contain duplicate coefficients", call. = FALSE)
  }
  idx
}

.lexsorted_coords <- function(coords) {
  if (nrow(coords) <= 1L) return(coords)
  ord <- do.call(order, lapply(seq_len(ncol(coords)), function(j) coords[, j]))
  coords[ord, , drop = FALSE]
}

.prepare_svp_inputs <- function(model, data, lon, lat, coords_euclidean, coords,
                                geographic, units, cluster, row_id, parm,
                                method, large_n_seed, landmarks, landmark_samples,
                                need_dir_sq = FALSE) {
  geographic <- .scalar_logical(geographic, "geographic")
  landmarks_val <- .integer_option(landmarks, "landmarks", 3)
  samples_val <- .integer_option(landmark_samples, "landmark_samples", 1)
  fit <- .fitted_model(model)
  if (!is.null(fit$weights)) {
    stop("SVP supports unweighted regressions only", call. = FALSE)
  }
  idx <- .resolve_svp_parm(names(fit$estimates), parm)
  coef_names <- names(fit$estimates)[idx]

  loc <- .prepare_fit_sites(fit, data, lon, lat, coords_euclidean, coords,
                            geographic, units, cluster, row_id)
  sites <- loc$sites
  method <- .resolve_geometry_method(method, nrow(sites$coords))
  approximate <- method == "nystrom"
  seed <- if (approximate) .uint32_option(large_n_seed, "large_n_seed") else NULL

  obs_scores <- .real_matrix(fit$scores[, idx, drop = FALSE], "Fitted scores")
  if (is.null(sites$group)) {
    site_scores <- obs_scores
  } else {
    site_scores <- unname(rowsum(obs_scores, sites$group, reorder = FALSE))
    storage.mode(site_scores) <- "double"
  }
  dir_sq_sums <- if (need_dir_sq) {
    directions <- fit$direction[, idx, drop = FALSE]
    as.double(colSums(directions * directions))
  } else {
    NULL
  }

  list(
    fit = fit,
    estimator = if (is.null(fit$z)) "ols" else "2sls",
    sites = sites,
    rows = loc$rows,
    geographic = loc$geographic,
    coef_names = coef_names,
    site_scores = site_scores,
    dir_sq_sums = dir_sq_sums,
    method = method,
    seed = seed,
    landmarks = landmarks_val,
    samples = samples_val,
    units = loc$units
  )
}

.svp_site_metadata <- function(prep, execution) {
  meta <- list(
    coef_names = prep$coef_names,
    estimator = prep$estimator,
    method = prep$method,
    observations = prep$rows,
    sites = prep$sites$ids,
    site_membership = if (is.null(prep$sites$group)) seq_along(prep$rows) else prep$sites$group,
    n_obs = length(prep$rows),
    n_sites = length(prep$sites$ids),
    coordinates = prep$sites$coords,
    coordinate_units = prep$units,
    execution = execution,
    backend = "rust"
  )
  if (identical(prep$method, "nystrom")) {
    meta$large_n_seed <- prep$seed
    meta$landmarks <- min(prep$landmarks, nrow(prep$sites$coords))
    meta$landmark_samples <- prep$samples
  }
  meta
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
                              method, large_n_seed, landmarks, landmark_samples,
                              need_dir_sq = FALSE)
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
  structure(c(out, .svp_site_metadata(prep, execution), list(
    stats = stats_df,
    q_search = q_search,
    avc = avc,
    cv_tolerance = cv_tolerance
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
                              method, large_n_seed, landmarks, landmark_samples,
                              need_dir_sq = TRUE)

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
    if (!identical(multipliers$method, prep$method)) {
      stop("Supplied spatial_svp_scale object uses method = '", multipliers$method,
           "', expected '", prep$method, "'", call. = FALSE)
    }
    if (!identical(as.integer(multipliers$n_sites), as.integer(nrow(prep$sites$coords))) ||
        !identical(multipliers$coordinate_units, prep$units) ||
        !identical(dim(multipliers$coordinates), dim(prep$sites$coords)) ||
        max(abs(.lexsorted_coords(multipliers$coordinates) - .lexsorted_coords(prep$sites$coords))) > 1e-12) {
      stop("Supplied spatial_svp_scale object was fit on a different spatial map", call. = FALSE)
    }
    mult_vec <- as.double(multipliers$multipliers)
  } else if (!is.null(multipliers)) {
    if (!is.numeric(multipliers) || is.logical(multipliers) || !is.null(dim(multipliers))) {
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
  structure(c(out, .svp_site_metadata(prep, execution), list(
    stats = stats_df,
    avc = avc
  )), class = "spatial_svp_scale")
}

print.spatial_svp_test <- function(x, ...) {
  q_label <- if (isTRUE(x$q_auto)) paste0(x$q, " (auto)") else as.character(x$q)
  cat("SVP stability test (", x$estimator, ", ", x$method, "), q = ", q_label,
      ", avc = ", format(x$avc), ", ", x$n_obs, " obs at ", x$n_sites,
      " sites, backend = rust (", x$execution$linalg_provider, ")\n", sep = "")
  if (identical(x$method, "nystrom") && !is.null(x$landmarks)) {
    cat("Nystrom approximation: seed = ", x$large_n_seed,
        ", landmarks = ", x$landmarks,
        ", samples = ", x$landmark_samples, "\n", sep = "")
  }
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
  if (identical(x$method, "nystrom") && !is.null(x$landmarks)) {
    cat("Nystrom approximation: seed = ", x$large_n_seed,
        ", landmarks = ", x$landmarks,
        ", samples = ", x$landmark_samples, "\n", sep = "")
  }
  print(x$stats, ...)
  invisible(x)
}

summary.spatial_svp_scale <- function(object, ...) {
  print.spatial_svp_scale(object, ...)
  if (is.finite(object$max_constraint_violation)) {
    cat("Max constraint violation:", format(object$max_constraint_violation, digits = 4), "| ")
  }
  cat("Diameter:", format(object$diameter), object$distance_units,
      "| Advisories:", if (length(object$advisories)) paste(object$advisories, collapse = ", ") else "none", "\n")
  invisible(object)
}

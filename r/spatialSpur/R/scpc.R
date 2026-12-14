.spatial_runtime_env <- new.env(parent = emptyenv())
.spatial_runtime_env$init_pid <- NULL

.onLoad <- function(libname, pkgname) {
  .spatial_runtime_env$init_pid <- Sys.getpid()
}

.is_forked_child <- function() {
  init <- .spatial_runtime_env$init_pid
  if (is.null(init)) {
    .spatial_runtime_env$init_pid <- Sys.getpid()
    return(FALSE)
  }
  !identical(Sys.getpid(), init)
}

.is_r_check_limit_cores <- function() {
  val <- trimws(Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = ""))
  nzchar(val) && !tolower(val) %in% c("false", "0", "no")
}

spatial_build_info <- function() .Call(wrap__rust_build_info)

.handle_native_result <- function(result) {
  if (inherits(result, "spatial_native_error")) {
    if (is.list(result) && !is.null(result$message)) {
      cls <- result$class
      if (!is.null(cls) && nzchar(cls)) {
        stop(structure(list(message = result$message, call = NULL),
                       class = c(cls, "error", "condition")))
      }
      stop(result$message, call. = FALSE)
    }
    stop(as.character(result), call. = FALSE)
  }
  result
}

.execution <- function(backend, nthreads) {
  if (!is.null(backend) && !identical(backend, "rust") && !identical(backend, "auto")) {
    stop("backend must be 'rust' or 'auto'", call. = FALSE)
  }
  threads <- if (!is.null(nthreads)) {
    as.integer(.integer_option(nthreads, "nthreads"))
  } else if (.is_forked_child()) {
    1L
  } else {
    NULL
  }
  if (.is_r_check_limit_cores() && (is.null(threads) || threads > 2L)) {
    threads <- 2L
  }
  c(spatial_build_info(), list(nthreads_requested = threads, backend = "rust"))
}

scpc <- function(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
                 cluster = NULL, ncoef = NULL, avc = 0.03, method = "auto",
                 large_n_seed = 1, uncond = FALSE, cvs = FALSE, backend = NULL,
                 nthreads = NULL, coords = NULL, geographic = FALSE, row_id = NULL,
                 units = NULL, inference = NULL, landmarks = 1000L,
                 landmark_samples = 20L, cv_tolerance = 0.001,
                 weight_benchmark = NULL) {
  execution <- .execution(backend, nthreads)
  uncond <- .scalar_logical(uncond, "uncond")
  cvs <- .scalar_logical(cvs, "cvs")
  geographic <- .scalar_logical(geographic, "geographic")
  avc <- .scalar_double(avc, "avc", gt = 0, lt = 1)
  cv_tolerance <- .scalar_double(cv_tolerance, "cv_tolerance", gt = 0)
  landmarks_val <- .integer_option(landmarks, "landmarks", 2)
  samples_val <- .integer_option(landmark_samples, "landmark_samples")
  fit <- as_spatial_fit(model)
  estimator <- if (!is.null(fit$weights)) "wls" else if (is.null(fit$z)) "ols" else "2sls"
  conditional <- paste0("conditional_", estimator)
  if (is.null(inference)) inference <- if (uncond) "unconditional" else conditional
  if (!inference %in% c(conditional, "unconditional") ||
      (uncond && inference != "unconditional")) {
    stop("The requested inference is incompatible with this fitted ", estimator, " model",
         call. = FALSE)
  }
  if (identical(inference, "conditional_wls")) {
    resolved_benchmark <- if (is.null(weight_benchmark)) "both" else weight_benchmark
    if (!is.character(resolved_benchmark) || length(resolved_benchmark) != 1L ||
        is.na(resolved_benchmark) || !resolved_benchmark %in% c("both", "raw", "precision")) {
      stop("weight_benchmark must be 'both', 'raw', or 'precision'", call. = FALSE)
    }
  } else {
    if (!is.null(weight_benchmark)) {
      stop("weight_benchmark is only supported for conditional WLS SCPC", call. = FALSE)
    }
    resolved_benchmark <- NULL
  }
  loc <- .prepare_fit_sites(fit, data, lon, lat, coords_euclidean, coords,
                            geographic, units, cluster, row_id)
  sites <- loc$sites
  rows <- loc$rows
  geographic <- loc$geographic
  method <- .resolve_geometry_method(method, nrow(sites$coords))
  approximate <- method == "nystrom"
  seed <- if (approximate) .uint32_option(large_n_seed, "large_n_seed")
  landmarks_reported <- if (approximate) min(landmarks_val, nrow(sites$coords)) else landmarks_val
  use <- seq_len(if (is.null(ncoef)) length(fit$estimates) else {
    .integer_option(ncoef, "ncoef", 1, length(fit$estimates))
  })
  coef_names <- names(fit$estimates)[use]
  conditional <- inference != "unconditional"
  is_wls <- !is.null(fit$weights)
  out <- .handle_native_result(.Call(wrap__rust_run_model_scpc,
    sites$coords, geographic, avc, cvs, as.double(fit$estimates[use]),
    if (!is_wls) .real_matrix(fit$scores, "Fitted scores"),
    if (!is_wls) fit$bread[use, , drop = FALSE],
    fit$bread_scales,
    if (conditional || is_wls) fit$x, if (conditional) fit$z,
    if (!is.null(sites$group)) sites$group - 1L,
    if (conditional && !is.null(fit$fe)) fit$fe - 1L,
    execution$nthreads_requested, inference, method,
    seed, as.integer(landmarks_val), as.integer(samples_val), cv_tolerance,
    if (conditional) fit$residualize, if (is_wls) fit$weights,
    if (is.null(resolved_benchmark)) "both" else resolved_benchmark,
    if (is_wls) fit$residuals, if (is_wls) as.double(fit$estimates)))
  if ("near_fitted_rank_cutoff" %in% out$advisories) {
    warning("The fitted SCPC design is close to the numerical rank cutoff. Check for nearly redundant regressors or instruments.",
            call. = FALSE)
  }
  dimnames(out$scpcstats) <- list(coef_names, c("coef", "se", "t", "p", "ci_lower", "ci_upper"))
  if (!is.null(out$scpccvs)) dimnames(out$scpccvs) <- list(coef_names, c("32%", "10%", "5%", "1%"))
  names(out$critical_95) <- coef_names
  rownames(out$wfin) <- as.character(sites$ids)
  metadata <- list(W = out$wfin, cv = out$cvfin, inference = inference, estimator = estimator,
    weight_benchmark = resolved_benchmark,
    method = method, avc = avc, observations = rows, sites = sites$ids, coordinates = sites$coords,
    site_membership = if (is.null(sites$group)) seq_along(rows) else sites$group,
    n_obs = length(rows), n_sites = length(sites$ids),
    coordinate_units = loc$units)
  approximation <- if (approximate) {
    list(approximation = list(seed = seed, landmarks = landmarks_reported, samples = samples_val))
  }
  out[c("wfin", "cvfin")] <- NULL
  structure(c(out, metadata, approximation, list(cv_tolerance = cv_tolerance,
    diagnostics = list(tied_eigenvalues = out$tied), execution = execution, backend = "rust")),
    class = "scpc")
}

.print_scpc_body <- function(obj, summary_mode = FALSE, ...) {
  if (summary_mode) {
    cat("SCPC Inference Summary\n")
    wb <- if (!is.null(obj$weight_benchmark)) paste(" | Weight benchmark:", obj$weight_benchmark) else ""
    cat("Inference:", obj$inference, "| Estimator:", obj$estimator, "| Method:",
        paste0(obj$method, wb), "\n")
    cat("Observations:", obj$n_obs, "| Sites:", obj$n_sites, "| q:", obj$q, "| avc:", obj$avc, "\n")
    cat("Backend: rust (", obj$execution$linalg_provider, ")\n", sep = "")
  } else {
    wb <- if (!is.null(obj$weight_benchmark)) paste0(", weight_benchmark = ", obj$weight_benchmark) else ""
    cat("SCPC ", obj$inference, wb, ", ", obj$method, ", q = ", obj$q, ", avc = ", format(obj$avc),
        ", backend = rust (", obj$execution$linalg_provider, ")\n", sep = "")
  }
  if (identical(obj$method, "nystrom") && !is.null(obj$approximation)) {
    cat("Nystrom approximation: seed = ", obj$approximation$seed,
        ", landmarks = ", obj$approximation$landmarks,
        ", samples = ", obj$approximation$samples, "\n", sep = "")
  }
  if (summary_mode) cat("\n")
  print(cbind(obj$scpcstats, critical_95 = obj$critical_95), ...)
  if (!is.null(obj$scpccvs)) {
    cat("\nTwo-sided critical values:\n")
    print(obj$scpccvs, ...)
  }
  if (summary_mode) {
    cat("\nCalibration: status =", obj$calibration_status, "| Rate units:", obj$rate_units,
        "| Profile:", obj$execution$profile_id, "\n")
  } else {
    cat("\nCalibration: status =", obj$calibration_status, ", rate_units =", obj$rate_units,
        ", profile =", obj$execution$profile_id, "\n")
  }
  if (isTRUE(obj$diagnostics$tied_eigenvalues)) {
    cat("\nNote: Leading spatial eigenvalues exhibited a numerical tie.\n")
  }
  if (identical(obj$inference, "conditional_2sls")) {
    cat("\nNote: Conditional 2SLS intervals rely on strong identification; ",
        "for weak IV, use scalar Anderson-Rubin testing.\n", sep = "")
  }
}

print.scpc <- function(x, ...) {
  .print_scpc_body(x, summary_mode = FALSE, ...)
  invisible(x)
}

coef.scpc <- function(object, ...) {
  stats::setNames(as.double(object$scpcstats[, "coef"]), rownames(object$scpcstats))
}

confint.scpc <- function(object, parm, level = 0.95, ...) {
  level <- .scalar_double(level, "level", gt = 0, lt = 1)
  cf <- coef.scpc(object)
  pnames <- rownames(object$scpcstats)
  if (missing(parm)) {
    parm <- pnames
  } else if (is.numeric(parm)) {
    if (anyNA(parm) || any(parm != trunc(parm)) || any(parm < 1L) || any(parm > length(pnames))) {
      stop("Unknown coefficient in parm", call. = FALSE)
    }
    parm <- pnames[as.integer(parm)]
  }
  idx <- match(parm, pnames)
  if (anyNA(idx)) {
    stop("Unknown coefficient in parm", call. = FALSE)
  }
  if (abs(level - 0.95) < 1e-12) {
    ci <- object$scpcstats[idx, c("ci_lower", "ci_upper"), drop = FALSE]
  } else {
    avail <- c(0.68, 0.90, 0.95, 0.99)
    col_idx <- which(abs(avail - level) < 1e-12)
    if (is.null(object$scpccvs) || length(col_idx) != 1L) {
      stop("Confidence level ", level, " is not available (pass cvs = TRUE for 68%/90%/99%)",
           call. = FALSE)
    }
    cv <- as.double(object$scpccvs[idx, col_idx])
    se <- as.double(object$scpcstats[idx, "se"])
    est <- as.double(cf[idx])
    ci <- cbind(est - cv * se, est + cv * se)
  }
  probs <- c((1 - level) / 2, (1 + level) / 2)
  colnames(ci) <- paste0(formatC(100 * probs, format = "fg", digits = 3), " %")
  rownames(ci) <- pnames[idx]
  ci
}

summary.scpc <- function(object, ...) {
  structure(list(object = object), class = "summary.scpc")
}

print.summary.scpc <- function(x, ...) {
  .print_scpc_body(x$object, summary_mode = TRUE, ...)
  invisible(x)
}

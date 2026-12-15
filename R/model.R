# Fitted regression state and the distinct, explicitly ordered spatial sites.

.real_matrix <- function(x, name) {
  if (!is.matrix(x) || !is.numeric(x) || nrow(x) == 0L || ncol(x) == 0L || any(!is.finite(x))) {
    stop(name, " must be a nonempty finite numeric matrix", call. = FALSE)
  }
  storage.mode(x) <- "double"
  x
}

.scalar_logical <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(name, " must be TRUE or FALSE", call. = FALSE)
  }
  x
}

.scalar_double <- function(x, name, gt = NULL, lt = NULL) {
  if (!is.numeric(x) || is.logical(x) || length(x) != 1L || is.na(x) || !is.finite(x)) {
    stop(name, " must be a single finite number", call. = FALSE)
  }
  val <- as.double(x)
  if (!is.null(gt) && !(val > gt)) stop(name, " must be greater than ", gt, call. = FALSE)
  if (!is.null(lt) && !(val < lt)) stop(name, " must be less than ", lt, call. = FALSE)
  val
}

.require_data_frame <- function(data) {
  if (!is.data.frame(data) || anyDuplicated(names(data))) {
    stop("data must be a data frame with unique column names", call. = FALSE)
  }
  data
}

.integer_option <- function(x, name, min = 1, max = .Machine$integer.max) {
  if (!is.numeric(x) || is.logical(x) || length(x) != 1L || is.na(x) || !is.finite(x) ||
      x != trunc(x) || x < min || x > max) {
    stop(name, " must be an integer in the supported range", call. = FALSE)
  }
  as.integer(x)
}

.uint32_option <- function(x, name) {
  if (!is.numeric(x) || is.logical(x) || length(x) != 1L || is.na(x) || !is.finite(x) ||
      x != trunc(x) || x < 0 || x > 4294967295) {
    stop(name, " must be an integer in [0, 2^32 - 1]", call. = FALSE)
  }
  as.double(x)
}

.scaled_svd <- function(x, right = FALSE) {
  scale <- apply(abs(x), 2L, max)
  scale[scale == 0] <- 1
  decomp <- svd(sweep(x, 2L, scale, "/"), nv = if (right) ncol(x) else 0L)
  decomp$rank <- sum(decomp$d > 1e-10 * decomp$d[1L])
  decomp$scale <- scale
  decomp
}

.coefficient_bread <- function(x, coefficients) {
  decomp <- .scaled_svd(x, right = TRUE)
  if (decomp$rank < ncol(x)) {
    omitted <- seq.int(decomp$rank + 1L, ncol(x))
    aliased <- apply(abs(decomp$v[, omitted, drop = FALSE]), 1L, max) > 1e-7
    stop("Fitted coefficients are not separately identified: ",
         paste(coefficients[aliased], collapse = ", "), call. = FALSE)
  }
  factor <- sweep(sweep(decomp$v, 2L, decomp$d, "/"), 1L, decomp$scale, "/")
  bread <- tcrossprod(factor)
  if (any(!is.finite(bread))) {
    stop("Fitted coefficient covariance exceeds the floating-point range", call. = FALSE)
  }
  bread
}

.has_offset <- function(formula, data = NULL) {
  terms_obj <- if (is.null(data)) {
    tryCatch(stats::terms(formula), error = function(e) NULL)
  } else {
    stats::terms(formula, data = data)
  }
  !is.null(terms_obj) && length(attr(terms_obj, "offset")) > 0L
}

.linear_fit <- function(coefficients, x, residuals, z = NULL, weights = NULL,
                        groups = NULL, source = NULL, host = "spatial_fit",
                        weight_name = NULL, iterations = 10000L, outcome_scale = 0) {
  x <- .real_matrix(x, "Fitted design")
  n <- nrow(x)
  if (!is.numeric(coefficients) || !is.null(dim(coefficients)) || length(coefficients) != ncol(x)) {
    stop("Coefficients must be a numeric vector matching the fitted design", call. = FALSE)
  }
  if (is.null(colnames(x))) colnames(x) <- names(coefficients)
  if (is.null(names(coefficients))) names(coefficients) <- colnames(x)
  if (is.null(names(coefficients))) names(coefficients) <- paste0("x", seq_len(ncol(x)))
  nm <- names(coefficients)
  if (anyNA(nm) || any(!nzchar(nm)) || anyDuplicated(nm) ||
      (!is.null(colnames(x)) && !identical(nm, colnames(x)))) {
    stop("Coefficient names must be unique and match the design columns in order", call. = FALSE)
  }
  if (anyNA(coefficients)) {
    # Diagnose the whole alias, including the retained column of an aliased pair.
    if (is.null(z) && is.null(weights)) .coefficient_bread(x, nm)
    stop("Fitted coefficients are not separately identified: ",
         paste(nm[is.na(coefficients)], collapse = ", "), call. = FALSE)
  }
  if (any(!is.finite(coefficients)) || !is.numeric(residuals) || !is.null(dim(residuals)) ||
      length(residuals) != n || any(!is.finite(residuals))) {
    stop("Supply finite coefficients and one structural residual per fitted row", call. = FALSE)
  }
  if (!is.null(z)) z <- .real_matrix(z, "Fitted instruments")
  if (!is.null(source)) {
    if (nrow(.require_data_frame(source)) != n) {
      stop("Stored estimation rows do not match the fitted design", call. = FALSE)
    }
    # A data.table can be reordered by reference even after fitting.
    source <- as.data.frame(source)[seq_len(n), , drop = FALSE]
    if (!length(groups) || host == "spatial_fit") {
      for (mat in list(x, z)) {
        for (name in intersect(colnames(mat), names(source))) {
          if (!isTRUE(all.equal(mat[, name], as.vector(source[[name]]),
                                check.attributes = FALSE, tolerance = 0))) {
            stop("Fitted design and data disagree", call. = FALSE)
          }
        }
      }
    }
  }
  rows <- rownames(source)
  if (is.null(rows)) rows <- rownames(x)
  if (is.null(rows)) rows <- as.character(seq_len(n))
  residuals <- as.double(residuals)[seq_len(n)]
  if (!is.null(weights)) {
    if (!is.null(z) || length(groups)) {
      stop("Only unweighted fits support instruments or absorbed fixed effects", call. = FALSE)
    }
    if (!is.numeric(weights) || !is.null(dim(weights)) || length(weights) != n ||
        any(!is.finite(weights)) || any(weights <= 0)) {
      stop("SCPC regression weights must be finite and strictly positive", call. = FALSE)
    }
    weights <- as.double(weights)[seq_len(n)]
  }

  residualize <- NULL
  max_fe_error <- 0
  if (length(groups) > 1L || (length(groups) && host == "spatial_fit")) {
    if (!requireNamespace("fixest", quietly = TRUE)) {
      stop("Install fixest to absorb fixed effects", call. = FALSE)
    }
    groups <- lapply(groups, function(g) match(g, unique(g)))
    residualize <- function(values, design = FALSE) {
      scale <- apply(abs(values), 2L, max)
      scale[scale == 0] <- 1
      within <- fixest::demean(sweep(values, 2L, scale, "/"), f = groups, tol = 1e-13,
                               iter = iterations, nthreads = 1L)
      if (design) {
        size <- apply(abs(within), 2L, max)
        if (any(size <= 1e-10) || any(apply(abs(residualize(within) - within), 2L, max) > 1e-7 * size)) {
          stop("Omit absorbed or numerically unresolved design and instrument columns", call. = FALSE)
        }
      }
      .real_matrix(sweep(within, 2L, scale, "*"), "Within spatial directions")
    }
    # fixest already retained its exact within-transformed fitting matrices.
    if (host == "spatial_fit") {
      max_fe_error <- max(abs(residualize(matrix(residuals)) - residuals))
      x <- residualize(x, design = TRUE)
      if (!is.null(z)) z <- residualize(z, design = TRUE)
    }
  }
  prep <- if (is.null(weights)) {
    .handle_native_result(.Call(wrap__rust_fitted_regression, x, residuals, as.double(coefficients),
                                z, outcome_scale, max_fe_error))
  }
  structure(c(list(x = x, z = z, estimates = coefficients, residuals = residuals,
                   weights = weights, weight_name = weight_name, rows = rows,
                   source = source, host = host,
                   fe = if (length(groups) == 1L) match(groups[[1L]], unique(groups[[1L]])),
                   residualize = if (length(groups) > 1L) residualize), prep),
            class = "spatial_fit")
}

spatial_fit <- function(coefficients, design, residuals, instruments = NULL, weights = NULL,
                        fixed_effects = NULL, data = NULL, outcome_scale = NULL) {
  if (!is.null(outcome_scale) && is.null(fixed_effects)) {
    stop("outcome_scale requires fixed_effects", call. = FALSE)
  }
  outcome_scale <- if (is.null(outcome_scale)) 0 else .scalar_double(outcome_scale, "outcome_scale")
  if (is.data.frame(design)) design <- as.matrix(design)
  if (is.data.frame(instruments)) instruments <- as.matrix(instruments)
  if (!is.null(data)) .require_data_frame(data)
  # Check each supplied column before as.data.frame can discard names or recycle rows.
  groups <- if (is.list(fixed_effects) && !is.data.frame(fixed_effects)) {
    fixed_effects
  } else {
    list(fixed_effects)
  }
  if (!is.null(fixed_effects) && any(vapply(groups, NROW, integer(1)) != nrow(design))) {
    stop("Fixed effects must identify a group for every fitted row", call. = FALSE)
  }
  inputs <- c(list(design, residuals, instruments, weights, data), groups)
  labels <- Filter(Negate(is.null), lapply(inputs, function(x) {
    if (is.null(dim(x))) names(x) else rownames(x)
  }))
  if (length(labels) && !all(vapply(labels, identical, logical(1), labels[[1L]]))) {
    stop("Fitted row names must match in order", call. = FALSE)
  }
  if (length(labels)) rownames(design) <- labels[[1L]]
  if (is.null(data)) data <- as.data.frame(design)
  if (!is.null(fixed_effects)) {
    fixed_effects <- as.data.frame(fixed_effects)
    if (!ncol(fixed_effects) || nrow(fixed_effects) != nrow(design) || anyNA(fixed_effects)) {
      stop("Fixed effects must identify a group for every fitted row", call. = FALSE)
    }
  }
  .linear_fit(coefficients, design, residuals, instruments, weights, fixed_effects, data,
              outcome_scale = outcome_scale)
}

.extract_lm <- function(model) {
  if (!is.null(model$offset) ||
      (!is.null(model$terms) && .has_offset(stats::formula(model), model$model))) {
    stop("SCPC does not support regression offsets", call. = FALSE)
  }
  if (is.null(model$model) && is.null(model[["x"]])) {
    stop("Retain the fitted model frame or design with lm(model = TRUE) or lm(x = TRUE)",
         call. = FALSE)
  }
  x <- if (is.null(model[["x"]])) stats::model.matrix(model) else model[["x"]]
  # residuals() can reinstate omitted rows with na.exclude.
  .linear_fit(stats::coef(model), x, model$residuals, weights = model$weights,
              source = model$model, host = "lm",
              weight_name = if (!is.null(model$weights) && is.name(model$call$weights)) {
                as.character(model$call$weights)
              })
}

.align_design <- function(x, columns, name) {
  if (is.null(x) || !all(columns %in% colnames(x))) {
    stop("Cannot align ", name, " to the fitted coefficients", call. = FALSE)
  }
  .real_matrix(x[, columns, drop = FALSE], name)
}

.extract_fixest <- function(model) {
  if (!identical(model$method, "feols")) {
    stop("SCPC supports fixest::feols() and ordinary 2SLS", call. = FALSE)
  }
  if (!is.null(model$offset) || .has_offset(model$fml_all$linear, model$data)) {
    stop("SCPC does not support regression offsets", call. = FALSE)
  }
  if (!is.null(model$slope_flag) && any(model$slope_flag != 0L)) {
    stop("SCPC does not support varying-slope absorbed effects", call. = FALSE)
  }
  if (is.null(model$X_demeaned)) {
    stop("Retain the fitted design with fixest::feols(demeaned = TRUE)", call. = FALSE)
  }
  estimates <- stats::coef(model)
  direction <- .align_design(model$X_demeaned, names(estimates), "Stored fixest design")
  x <- direction
  z <- NULL
  if (isTRUE(model[["is_iv"]]) || isTRUE(model[["iv"]])) {
    if (!is.null(model[["weights"]])) {
      stop("Only unweighted fits support instruments", call. = FALSE)
    }
    if (is.null(model$iv_first_stage) || !identical(as.integer(model$iv_stage), 2L)) {
      stop("Retain the fitted fixest 2SLS model and its first stages", call. = FALSE)
    }
    endog <- model$iv_endo_names
    fitted_names <- model$iv_endo_names_fit
    for (i in seq_along(endog)) {
      first <- model$iv_first_stage[[endog[i]]]
      if (is.null(first$X_demeaned) || is.null(first$y_demeaned) ||
          length(first$y_demeaned) != nrow(x) || !fitted_names[i] %in% colnames(x)) {
        stop("First-stage matrices do not identify the fitted 2SLS sample", call. = FALSE)
      }
      if (is.null(z)) z <- .real_matrix(first$X_demeaned, "Stored fixest instruments")
      if (!isTRUE(all.equal(z, first$X_demeaned))) {
        stop("The fitted first stages use inconsistent instrument designs", call. = FALSE)
      }
      x[, fitted_names[i]] <- first$y_demeaned
    }
    z_svd <- .scaled_svd(z)
    qz <- z_svd$u[, seq_len(z_svd$rank), drop = FALSE]
    fitted <- qz %*% crossprod(qz, x)
    if (!isTRUE(all.equal(unname(fitted), unname(direction), tolerance = 1e-7))) {
      stop("Stored first stages do not reproduce the fitted 2SLS projections", call. = FALSE)
    }
  }
  source <- model$data
  if (!is.null(source) && !is.null(model$obs_selection)) {
    sel <- model$obs_selection
    nms <- names(sel)
    for (i in seq_along(sel)) {
      if (!is.null(nms) && identical(nms[i], "subset")) next
      source <- source[sel[[i]], , drop = FALSE]
    }
  }
  # weights(model) expands omitted rows. The stored vector is in estimation order.
  .linear_fit(estimates, x, model$residuals, z, model[["weights"]], model$fixef_id,
              source, "fixest", iterations = max(10000L, model$fixef.iter))
}

.extract_ivreg <- function(model) {
  # AER's original ivreg fits ordinary 2SLS and has no method field.
  if ((!is.null(model$method) && model$method != "OLS") || !is.null(model$weights) ||
      !is.null(model$offset) || any(vapply(model$terms, function(t) length(attr(t, "offset")) > 0L,
                                         logical(1)))) {
    stop("ivreg requires ordinary unweighted 2SLS without offsets", call. = FALSE)
  }
  if (is.null(model$model) && is.null(model[["x"]])) {
    stop("Retain the ivreg model frame or matrices", call. = FALSE)
  }
  .linear_fit(stats::coef(model), stats::model.matrix(model, component = "regressors"),
              model$residuals, stats::model.matrix(model, component = "instruments"),
              source = model$model, host = "ivreg")
}

as_spatial_fit <- function(model) UseMethod("as_spatial_fit")

as_spatial_fit.default <- function(model) {
  if (identical(class(model), "spatial_fit")) return(model)
  if (inherits(model, "mlm")) stop("SCPC supports single-response lm fits", call. = FALSE)
  if (identical(class(model), "lm")) return(.extract_lm(model))
  if (identical(class(model), "fixest")) return(.extract_fixest(model))
  if (identical(class(model), "ivreg")) return(.extract_ivreg(model))
  stop("SCPC supports lm, fixest, ordinary ivreg 2SLS and spatial_fit models", call. = FALSE)
}

.coordinate_columns <- function(lon, lat, coords_euclidean) {
  if (!is.null(coords_euclidean)) {
    if (!is.null(lon) || !is.null(lat) || !is.character(coords_euclidean) ||
        length(coords_euclidean) == 0L || anyNA(coords_euclidean) ||
        any(!nzchar(coords_euclidean)) || anyDuplicated(coords_euclidean)) {
      stop("Supply distinct valid coordinate column names for coords_euclidean", call. = FALSE)
    }
    return(coords_euclidean)
  }
  if (!is.character(lon) || !is.character(lat) || length(lon) != 1L ||
      length(lat) != 1L || is.na(lon) || is.na(lat) || !nzchar(lon) || !nzchar(lat) ||
      identical(lon, lat)) {
    stop("Supply both lon and lat, or coords_euclidean", call. = FALSE)
  }
  c(lon, lat)
}

.canonical_coordinates <- function(coords, geographic) {
  coords <- .real_matrix(coords, "Coordinates")
  if (geographic) {
    coords[] <- .handle_native_result(.Call(wrap__rust_canonical_lonlat, coords))
  }
  coords
}

.read_coordinates <- function(data, columns, geographic) {
  values <- lapply(columns, function(name) {
    column <- data[[name]]
    if (!is.numeric(column) || !is.null(dim(column)) || any(!is.finite(column))) {
      stop("Coordinate column '", name, "' must be numeric and finite", call. = FALSE)
    }
    as.double(column)
  })
  .canonical_coordinates(do.call(cbind, values), geographic)
}

.match_frame <- function(fit, data, row_id, spatial) {
  source <- fit$source
  external <- !is.null(data)
  if (is.null(source) && fit$host == "fixest") {
    stop("Save fitted row identity with fixest::feols(data.save = TRUE), or supply coords in fitted order",
         call. = FALSE)
  }
  if (is.null(data)) {
    if (is.null(source)) stop("Supply data or coords in fitted order", call. = FALSE)
    data <- source
  }
  .require_data_frame(data)
  if (!is.null(row_id)) {
    if (!is.character(row_id) || length(row_id) != 1L || is.na(row_id) || !nzchar(row_id)) {
      stop("row_id must be a single column name", call. = FALSE)
    }
    if (!row_id %in% names(data)) {
      stop("Supplied data does not contain row_id '", row_id, "'", call. = FALSE)
    }
    if (is.null(source) || !row_id %in% names(source)) {
      stop("Fitted model data does not contain row_id '", row_id,
           "'. Set row names before fitting or supply coords in fitted order.", call. = FALSE)
    }
    rows <- source[[row_id]]
    labels <- data[[row_id]]
  } else {
    rows <- fit$rows
    labels <- rownames(data)
  }
  if (length(rows) != nrow(fit$x) || anyNA(rows) || anyNA(labels) ||
      anyDuplicated(rows) || anyDuplicated(labels)) {
    stop("The row identifiers must uniquely identify observations in both frames", call. = FALSE)
  }
  position <- match(rows, labels)
  if (anyNA(position)) stop("Supplied data does not identify every fitted row", call. = FALSE)
  out <- data[position, , drop = FALSE]
  if (!is.null(source) && !is.null(fit$weight_name) && fit$weight_name %in% names(out)) {
    source[[fit$weight_name]] <- fit$weights
  }
  common <- setdiff(intersect(names(source), names(out)), spatial)
  if (external && is.null(row_id) && identical(labels, as.character(seq_len(nrow(data))))) {
    # lm stores weights under a generated name. On the estimation frame,
    # the original row numbers distinguish repeated responses and regressors.
    keys <- as.data.frame(data)[common]
    tied <- !length(common) || any(duplicated(keys)[position]) ||
      any(duplicated(keys, fromLast = TRUE)[position])
    complete <- fit$host == "lm" && all(names(source) %in% c(names(out), "(weights)"))
    if (!length(common) || (tied && !complete)) {
      stop("Default row numbers do not identify fitted observations. ",
           "Supply the saved model columns, a row_id saved in both frames, ",
           "or coords in fitted order.", call. = FALSE)
    }
    # A coordinate or cluster label can itself be a fitted regressor.
    if (tied) common <- intersect(names(source), names(out))
    if (tied && any(fit$weights != fit$weights[1L])) {
      warning("Repeated fitted values with varying weights rely on the original row order. ",
              "If you reset row names after sorting, supply coords in fitted order.", call. = FALSE)
    }
  }
  if (length(common) && !all(vapply(common, function(name) {
    isTRUE(all.equal(source[[name]], out[[name]], check.attributes = FALSE, tolerance = 0))
  }, logical(1)))) {
    stop("Supplied data values disagree with the fitted observations", call. = FALSE)
  }
  list(data = out, rows = rows)
}

.make_sites <- function(coords, rows, group) {
  if (nrow(coords) != length(rows)) {
    stop("Coordinates must have one row per fitted observation", call. = FALSE)
  }
  if (is.null(group)) return(list(coords = coords, ids = rows, group = NULL))
  if (length(group) != length(rows) || !is.null(dim(group)) || anyNA(group, recursive = TRUE)) {
    stop("Supply one nonmissing cluster label per fitted observation", call. = FALSE)
  }
  ids <- unique(group)
  group_id <- match(group, ids)
  sites <- coords[match(ids, group), , drop = FALSE]
  if (any(coords != sites[group_id, , drop = FALSE])) {
    stop("Coordinates must be constant within each spatial cluster", call. = FALSE)
  }
  list(coords = sites, ids = ids, group = group_id)
}

.prepare_fit_sites <- function(fit, data, lon, lat, coords_euclidean, coords,
                               geographic, units, cluster, row_id) {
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
  coord_units <- if (is.null(units)) {
    if (geographic) "meters" else "coordinate units"
  } else {
    units
  }
  list(sites = sites, rows = rows, geographic = geographic, units = coord_units)
}

.resolve_geometry_method <- function(method, n_sites) {
  if (identical(method, "approx")) method <- "nystrom"
  method <- match.arg(method, c("auto", "exact", "nystrom"))
  if (method == "auto") if (n_sites >= 4500L) "nystrom" else "exact" else method
}

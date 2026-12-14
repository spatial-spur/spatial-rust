library(spatialSpur)

assert_error <- function(expr, pattern) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"), grepl(pattern, conditionMessage(error)))
}

set.seed(937)
n <- 84L
d <- data.frame(y = rnorm(n), x = rnorm(n), w = rnorm(n), z = rnorm(n),
                lon = -104 + 8 * runif(n), lat = 32 + 10 * runif(n),
                g = rep(1:7, 12), h = rep(1:6, each = 14),
                id = 200 + seq_len(n), row.names = paste0("id", seq_len(n)))
d$u <- 1.7 * d$z + rnorm(n)
d$y <- d$y + d$x + d$u
d$y[seq(3, n, by = 5)] <- NA
fit <- lm(y ~ x, d, na.action = na.exclude)
one <- scpc(fit, d, lon = "lon", lat = "lat", nthreads = 1L, backend = "rust", cvs = TRUE)
reorder <- sample(n)
two <- scpc(fit, d[reorder, ], lon = "lon", lat = "lat", nthreads = 1L, cvs = TRUE)
stopifnot(identical(one$scpcstats, two$scpcstats), one$n_obs == sum(!is.na(d$y)),
          identical(one$observations, rownames(d)[!is.na(d$y)]),
          max(abs(one$critical_95 - one$scpccvs[, "5%"])) < 1e-12,
          identical(one$execution$spec_version, spatial_build_info()$spec_version))
cal <- one$mesh_summary$calibration
stopifnot(abs(cal$residual) < 1e-12, nzchar(cal$criterion),
          cal$bracket_norm[1] <= one$c0_norm, one$c0_norm <= cal$bracket_norm[2])

with_alias <- transform(d, alias = 2 * x)
for (uncond in c(FALSE, TRUE)) {
  assert_error(scpc(lm(y ~ x + alias, with_alias), with_alias, lon = "lon", lat = "lat",
                    uncond = uncond), "not separately identified.*x, alias")
}
assert_error(scpc(lm(y ~ x + offset(w), d), d, lon = "lon", lat = "lat"),
             "does not support regression offsets")
assert_error(spurtest_i1resid(y ~ x + offset(w), d, lon = "lon", lat = "lat"),
             "does not support a regression offset")

# All adapters must retain the fitted sample and the structural errors.
inference_table <- function(result) {
  cbind(result$scpcstats, critical_95 = result$critical_95)
}
as_spatial_fit.example_fit <- function(model) model$fit
local({
  sample <- d[!is.na(d$y), ]
  x <- model.matrix(fit)
  b <- coef(fit)
  e <- fit$residuals
  s <- spatial_fit(b, x, e, data = sample)
  other <- structure(list(fit = s), class = "example_fit")
  stopifnot(identical(scpc(s, lon = "lon", lat = "lat", nthreads = 1L)$scpcstats,
                      one$scpcstats),
            identical(as_spatial_fit(other), s))
  coords <- as.matrix(sample[c("lon", "lat")])
  check <- function(m, ncoef = NULL) {
    inference_table(scpc(
      m,
      coords = coords,
      geographic = TRUE,
      nthreads = 1L,
      ncoef = ncoef
    ))
  }
  test <- function(m) svptest(m, coords = coords, geographic = TRUE, q = 4L, nthreads = 1L)
  stopifnot(identical(check(other), inference_table(one)),
            identical(test(other)$statistic, test(fit)$statistic))
  units <- c(1, 1e170)
  scaled <- spatial_fit(b / units, sweep(x, 2L, units, "*"), e)
  stopifnot(max(abs(check(scaled)[, c("t", "p")] - check(s)[, c("t", "p")])) < 1e-9)
  assert_error(spatial_fit(rev(b), x, e), "names")
  assert_error(spatial_fit(b, x, rev(e)), "order")
  assert_error(spatial_fit(b, x, unname(rev(e))), "normal equations")
  assert_error(spatial_fit(b, x, e, weights = -sample$id), "positive")
  assert_error(spatial_fit(b, x, e, weights = sample$id, instruments = x), "unweighted")
  assert_error(spatial_fit(b, x, e, data = transform(sample, x = -x)), "disagree")
  assert_error(spatial_fit(b, unname(x), unname(e), data = sample[nrow(sample):1L, ]), "disagree")
  assert_error(spatial_fit(b, x, e, instruments = sample[c("w", "z")],
                           data = transform(sample, z = -z)), "disagree")
  assert_error(spatial_fit(1, matrix(rep(c(1, -1), 20)), 1:40 - 20.5,
                           instruments = matrix(1, 40)), "2SLS projection")

  if (requireNamespace("fixest", quietly = TRUE)) {
    weighted <- fixest::feols(y ~ x, d, weights = ~id, demeaned = TRUE,
                              data.save = TRUE, notes = FALSE)
    ref <- lm(y ~ x, d, weights = id)
    manual <- spatial_fit(coef(ref), model.matrix(ref), ref$residuals, weights = sample$id)
    actual <- scpc(weighted, d[reorder, ], row_id = "id", lon = "lon", lat = "lat", nthreads = 1L)
    stopifnot(identical(actual$observations, sample$id), actual$estimator == "wls",
              max(abs(inference_table(actual) - check(ref))) < 1e-10,
              max(abs(check(manual) - check(ref))) < 1e-10)
    assert_error(test(weighted), "unweighted")
    stale <- weighted
    stale$data$x <- rev(stale$data$x)
    assert_error(as_spatial_fit(stale), "disagree")
    assert_error(check(fixest::feols(y ~ x | u ~ z, d, weights = ~id, demeaned = TRUE,
                                    notes = FALSE)), "unweighted")
    assert_error(check(fixest::feols(y ~ x | g, d, weights = ~id, demeaned = TRUE,
                                    notes = FALSE)), "unweighted")
    fe <- fixest::feols(y ~ x | g + h, sample, demeaned = TRUE, notes = FALSE)
    groups <- sample[c("g", "h")]
    absorbed <- spatial_fit(coef(fe), as.matrix(sample["x"]), fe$residuals,
                            fixed_effects = groups)
    explicit <- check(lm(y ~ x + factor(g) + factor(h), sample), 2L)["x", ]
    stopifnot(
      max(abs(check(absorbed)["x", ] - explicit)) < 1e-8,
      max(abs(check(fe)["x", ] - explicit)) < 1e-8
    )
    g <- setNames(groups$g, rownames(groups))
    h <- setNames(groups$h, rownames(groups))
    bad_g <- setNames(g, rev(names(g)))
    for (bad in list(bad_g, list(g = as.matrix(bad_g)), list(g = g, h = rev(h)), list(g = rev(g), h = h))) {
      assert_error(spatial_fit(coef(fe), sample["x"], fe$residuals, fixed_effects = bad), "order")
    }
    for (ok in list(list(g = g, h = h), unname(as.matrix(groups)))) {
      s <- spatial_fit(coef(fe), sample["x"], fe$residuals, fixed_effects = ok)
      stopifnot(max(abs(check(s) - check(fe))) < 1e-8)
    }
    assert_error(spatial_fit(c(coef(fe), h = 0), sample[c("x", "h")], fe$residuals,
                             fixed_effects = groups), "absorbed|not separately identified")
    assert_error(spatial_fit(coef(fe), as.matrix(sample["x"]), sample$y - sample$x * coef(fe),
                             fixed_effects = groups), "residuals.*fixed effects")
    shifted <- transform(sample, y = y + 1e11)
    high <- fixest::feols(y ~ x | g, shifted, demeaned = TRUE)
    manual_fe <- function(u, scale) {
      spatial_fit(coef(high), sample["x"], u, fixed_effects = sample["g"], outcome_scale = scale)
    }
    actual <- manual_fe(high$residuals, max(abs(shifted$y)))
    expected <- check(lm(y ~ x + factor(g), sample))["x", ]
    stopifnot(max(abs(check(actual)["x", ] - expected)) < 2e-4)
    assert_error(manual_fe(high$residuals + 0.5, 1e30), "residuals.*fixed effects")
    assert_error(manual_fe(high$residuals + actual$x[, 1L], 1e30), "normal equations")
    assert_error(manual_fe(high$residuals, -1), "scale")
  }
  if (requireNamespace("ivreg", quietly = TRUE)) {
    iv <- ivreg::ivreg(y ~ x + u | x + z + w, data = d, na.action = na.exclude)
    out <- scpc(iv, d[reorder, ], lon = "lon", lat = "lat", nthreads = 1L)
    x <- model.matrix(~ x + u, sample)
    z <- model.matrix(~ x + z + w, sample)
    xhat <- qr.fitted(qr(z), x)
    e <- sample$y - drop(x %*% coef(iv))
    influence <- xhat %*% solve(crossprod(xhat))
    se <- sqrt(out$n_sites / out$q * colSums(crossprod(out$W[, -1], influence * e)^2))
    stopifnot(out$estimator == "2sls", identical(out$observations, rownames(sample)),
              max(abs(out$scpcstats[, "se"] - se)) < 1e-10,
              max(abs(check(spatial_fit(coef(iv), x, e, instruments = z)) - inference_table(out))) < 1e-10,
              test(iv)$estimator == "2sls")
    assert_error(check(ivreg::ivreg(y ~ x + u | x + z, data = d, weights = id)), "unweighted")
    robust <- ivreg::ivreg(y ~ x + u | x + z, data = d, method = "M")
    assert_error(check(robust), "ordinary")
  }
})

if (requireNamespace("fixest", quietly = TRUE)) {
  d$clipw <- pmax(quantile(d$w, .1), pmin(d$w, quantile(d$w, .9)))
  a <- fixest::feols(y ~ x + pmax(quantile(w, .1), pmin(w, quantile(w, .9))) | g + h,
                     d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  rows <- fixest::obs(a)
  # Compare with a literal precomputed column on the sample over which fixest evaluated it.
  b <- fixest::feols(y ~ x + clipw | g + h, d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  stopifnot(isTRUE(all.equal(unname(a$X_demeaned), unname(b$X_demeaned), tolerance = 1e-12)))
  opts <- list(lon = "lon", lat = "lat", nthreads = 2L, backend = "rust")
  result <- do.call(scpc, c(list(a, d[reorder, ], row_id = "id"), opts))
  literal <- do.call(scpc, c(list(b, d), opts))
  stopifnot(isTRUE(all.equal(unname(result$scpcstats), unname(literal$scpcstats), tolerance = 1e-11)),
            identical(result$observations, d$id[rows]))
  iv <- fixest::feols(y ~ x | g + h | u ~ z, d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  fit_iv <- do.call(scpc, c(list(iv, d), opts))
  stopifnot(fit_iv$estimator == "2sls", fit_iv$inference == "conditional_2sls")
  fi <- iv$iv_first_stage[["u"]]
  x <- iv$X_demeaned
  x[, "fit_u"] <- fi$y_demeaned
  direction <- qr.fitted(qr(fi$X_demeaned), x)
  bread <- solve(crossprod(direction))
  target <- sqrt(fit_iv$n_sites / fit_iv$q) *
    sqrt(colSums(crossprod(fit_iv$W[, -1], (direction * iv$residuals) %*% bread)^2))
  stopifnot(max(abs(target - fit_iv$scpcstats[, "se"])) < 1e-12)
  if (requireNamespace("ivreg", quietly = TRUE)) {
    dummy <- ivreg::ivreg(
      y ~ x + u + factor(g) + factor(h) | x + z + factor(g) + factor(h),
      data = d
    )
    expected <- do.call(scpc, c(list(dummy, d, ncoef = 3L), opts))
    actual <- inference_table(fit_iv)[c("x", "fit_u"), ]
    stopifnot(max(abs(actual - inference_table(expected)[c("x", "u"), ])) < 1e-8)
  }
}

opts <- list(lon = "lon", lat = "lat", q = 4L, nrep = 200L, nthreads = 1L, backend = "rust")
set.seed(384)
control <- replicate(4, rnorm(n))
set.seed(384)
observed <- replicate(4, {
  values <- rnorm(n)
  do.call(spurtest_i0, c(list("y", transform(d, y = values)), opts))
  values
})
stopifnot(identical(control, observed))
rm(".Random.seed", envir = .GlobalEnv)
invisible(do.call(spurtest_i0, c(list("x", d), opts)))
stopifnot(!exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
set.seed(52)
caller <- .Random.seed
assert_error(do.call(spurtest_i0, c(list("x", transform(d, x = 7)), opts)), "uninformative|constant|variation")
stopifnot(identical(caller, .Random.seed))
assert_error(do.call(spurtest_i0, c(list("x", d, seed = -1), opts)), "seed")
stopifnot(identical(caller, .Random.seed))

distances <- do.call(spurhalflife, c(list("x", d), opts))
relative <- do.call(spurhalflife, c(list("x", d, normdist = TRUE), opts))
stopifnot(distances$distance_units == "meters", relative$normdist,
          identical(distances$components, relative$components * distances$max_dist),
          any(grepl("sample diameters", capture.output(print(relative)))))
p <- do.call(spur, c(list(y ~ x, d), opts))
stopifnot(p$levels$n_obs == p$transformed$n_obs, p$levels$backend == "rust",
          identical(rownames(p$transformed$scpcstats), "x"),
          identical(caller, .Random.seed))

regular <- data.frame(y = 0:16, lon = -120 + (0:16)/4, lat = 0)
tr <- spurtransform(~y, regular, lon = "lon", lat = "lat", transformation = "nn", nthreads = 1L)
stopifnot(identical(tr$h_y, c(-1, rep(0, 15), 1)))
regular$y <- 1e12
tr <- spurtransform(~y, regular, lon = "lon", lat = "lat", transformation = "iso", radius = 1e6, nthreads = 1L)
stopifnot(all(tr$h_y == 0), nrow(load_chetty_data()) == 741L)

stopifnot(identical(spatial_build_info()$package_version, as.character(packageVersion("spatialSpur"))))

dot_fit <- lm(y ~ ., d[, c("y", "x", "u")])
dot_scpc <- scpc(dot_fit, d, lon = "lon", lat = "lat", nthreads = 1L, cvs = TRUE)
stopifnot(length(coef(dot_scpc)) == 3L,
          all(dim(confint(dot_scpc, level = 0.90)) == c(3L, 2L)),
          any(grepl("avc", capture.output(summary(dot_scpc)))))
assert_error(scpc(lm(cbind(y, x) ~ u, d), d, lon = "lon", lat = "lat"), "single-response")

auto <- d
rownames(auto) <- NULL
auto$y <- as.integer(auto$y > 0)
auto$x <- as.integer(auto$x > 0)
auto_fit <- lm(y ~ x, auto)
auto_wls <- lm(y ~ x, auto, weights = id)
locations <- auto[reorder, c("lon", "lat")]
for (m in list(auto_fit, lm(y ~ 1, auto), auto_wls)) {
  stopifnot(identical(scpc(m, auto, lon = "lon", lat = "lat", nthreads = 1L)$scpcstats,
                      scpc(m, locations, lon = "lon", lat = "lat", nthreads = 1L)$scpcstats))
}
rownames(locations) <- NULL
assert_error(scpc(auto_fit, locations, lon = "lon", lat = "lat"), "row_id.*coords")
assert_error(scpc(auto_fit, transform(locations, x = auto$x), lon = "lon", lat = "lat"),
             "row_id.*coords")
assert_error(scpc(auto_fit, transform(auto, x = 1L - x), coords_euclidean = c("x", "lon")),
             "disagree")
assert_error(scpc(auto_wls, transform(auto, id = rev(id)), lon = "lon", lat = "lat"), "disagree")
order_warning <- tryCatch(
  scpc(lm(y ~ x, auto, weights = id + 1), auto, lon = "lon", lat = "lat", nthreads = 1L),
  warning = identity
)
stopifnot(inherits(order_warning, "warning"), grepl("original row order", conditionMessage(order_warning)))

id_fit <- lm(y ~ x, d)
assert_error(
  scpc(id_fit, d[reorder, ], row_id = "id", lon = "lon", lat = "lat", nthreads = 1L),
  "does not contain row_id"
)
coord_only <- d[reorder, c("id", "lon", "lat")]
rownames(coord_only) <- NULL
assert_error(
  scpc(id_fit, coord_only, row_id = "id", lon = "lon", lat = "lat", nthreads = 1L),
  "does not contain row_id"
)
if (requireNamespace("fixest", quietly = TRUE)) {
  fe_id_fit <- fixest::feols(y ~ x, d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  fe_id_full <- scpc(fe_id_fit, d, lon = "lon", lat = "lat", nthreads = 1L)
  fe_id_shuf <- scpc(fe_id_fit, coord_only, row_id = "id", lon = "lon", lat = "lat", nthreads = 1L)
  stopifnot(
    identical(fe_id_shuf$observations, d$id[!is.na(d$y)]),
    isTRUE(all.equal(unname(fe_id_full$scpcstats), unname(fe_id_shuf$scpcstats), tolerance = 1e-12))
  )
}

one_fit <- lm(y ~ 0 + x, d)
one_scpc <- scpc(one_fit, d, lon = "lon", lat = "lat", nthreads = 1L, cvs = TRUE)
stopifnot(
  identical(names(coef(one_scpc)), "x"),
  identical(dim(confint(one_scpc)), c(1L, 2L)),
  identical(rownames(confint(one_scpc)), "x"),
  identical(confint(one_scpc, "x"), confint(one_scpc)),
  identical(confint(one_scpc, 1L), confint(one_scpc)),
  identical(dim(confint(one_scpc, "x", level = 0.90)), c(1L, 2L)),
  identical(dim(confint(p$transformed)), c(1L, 2L)),
  identical(rownames(confint(p$transformed, "x")), "x"),
  identical(names(coef(p$transformed)), "x")
)
assert_error(confint(one_scpc, "missing"), "Unknown coefficient")
assert_error(confint(one_scpc, level = 0.9000001), "not available")

if (requireNamespace("fixest", quietly = TRUE)) {
  sub_fit <- fixest::feols(y ~ x, d, subset = d$g > 0, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  sub_scpc <- scpc(sub_fit, d, lon = "lon", lat = "lat", nthreads = 1L)
  stopifnot(identical(sub_scpc$observations, rownames(d)[fixest::obs(sub_fit)]))
  split_fits <- fixest::feols(y ~ x, d, subset = d$h <= 4L, split = ~g, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  for (sf in split_fits) {
    sf_scpc <- scpc(sf, d, lon = "lon", lat = "lat", nthreads = 1L)
    stopifnot(identical(sf_scpc$observations, rownames(d)[fixest::obs(sf)]))
  }
  d_sing <- d
  d_sing$g_sing <- d_sing$g
  keep_idx <- which(d_sing$g_sing == 1L & !is.na(d_sing$y))[1L]
  d_sing$g_sing[d_sing$g_sing == 1L & seq_len(nrow(d_sing)) != keep_idx] <- 2L
  sing_fits <- fixest::feols(y ~ x | g_sing, d_sing, subset = d_sing$h <= 4L, split = ~h,
                             fixef.rm = "singleton", demeaned = TRUE, data.save = TRUE, notes = FALSE)
  sing_one <- sing_fits[[1L]]
  sing_scpc <- scpc(sing_one, d_sing, lon = "lon", lat = "lat", nthreads = 1L)
  stopifnot(identical(sing_scpc$observations, rownames(d_sing)[fixest::obs(sing_one)]))
  glm_fit <- fixest::feglm(I(y > 0) ~ x, d, family = "binomial", notes = FALSE)
  assert_error(scpc(glm_fit, d, lon = "lon", lat = "lat"), "feols")
  slope_fit <- fixest::feols(y ~ 1 | g[x], d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  assert_error(scpc(slope_fit, d, lon = "lon", lat = "lat", uncond = TRUE), "varying-slope")
}

set.seed(123)
before_null <- .Random.seed
assert_error(do.call(spurtest_i0, c(list("x", d), within(opts, { seed <- NULL }))), "seed = NULL")
stopifnot(identical(before_null, .Random.seed))

# V09-V10 checks: uint32 seed, unequal nrep_tune, spurhalflife_point, strict lm class,
# separable constant vs full-indicator in spur(), NN 1e15 translation, and metadata attrs.
u32 <- do.call(spurtest_i0, c(list("x", d, seed = 4294967295, nrep_tune = 31L), opts))
u32_b <- do.call(spurtest_i0, c(list("x", d, seed = 4294967295, nrep_tune = 31L), opts))
stopifnot(identical(u32$pvalue, u32_b$pvalue),
          identical(u32$draw_provenance$b_tuning, 31L),
          identical(before_null, .Random.seed))

dbl_10 <- do.call(spurtest_i0, list("x", d, lon = "lon", lat = "lat", q = 4, nrep = 10, seed = 42, nthreads = 1))
dbl_200 <- do.call(spurtest_i0, list("x", d, lon = "lon", lat = "lat", q = 4, nrep = 200, seed = 42, nthreads = 1))
stopifnot(identical(dbl_10$simulation$inference_draws, 10L),
          identical(dbl_200$simulation$inference_draws, 200L))

hl_set <- do.call(spurhalflife, c(list("x", d), opts))
hl_pt <- do.call(spurhalflife_point, c(list("x", d, h0 = hl_set$trace$h_phys[2L]), opts))
stopifnot(identical(hl_pt$exceedance_count, hl_set$trace$exceedance_count[2L]),
          identical(hl_pt$pvalue, hl_set$trace$pvalue[2L]),
          is.logical(hl_set$exact_inf_accepted),
          is.logical(hl_set$upper_bound_is_inf))
hl_pt_inf <- do.call(spurhalflife_point, c(list("x", d, h0 = Inf), opts))
stopifnot(hl_pt_inf$t0 == 1, identical(hl_pt_inf$accepted, hl_set$exact_inf_accepted))

sub_lm <- lm(y ~ x, d)
class(sub_lm) <- c("custom_lm", "lm")
assert_error(scpc(sub_lm, d, lon = "lon", lat = "lat", nthreads = 1L), "SCPC supports lm")

# Native WLS SCPC: constant weights == OLS, precision == sqrt(w) OLS, both == max(raw, precision).
d_w <- d[!is.na(d$y), ]
d_w$wt <- exp(seq(-1.2, 1.8, length.out = nrow(d_w)))
ols_w_ref <- scpc(lm(y ~ x, d_w), d_w, lon = "lon", lat = "lat", cvs = TRUE, nthreads = 1L)
wls_const_fit <- lm(y ~ x, d_w, weights = rep(3.5, nrow(d_w)))
for (wb in c("both", "raw", "precision")) {
  res_wc <- scpc(wls_const_fit, d_w, lon = "lon", lat = "lat", cvs = TRUE,
                 weight_benchmark = wb, nthreads = 1L)
  stopifnot(identical(res_wc$estimator, "wls"),
            identical(res_wc$inference, "conditional_wls"),
            identical(res_wc$weight_benchmark, wb),
            max(abs(res_wc$scpcstats - ols_w_ref$scpcstats)) < 1e-10)
}
wls_fit <- lm(y ~ x, d_w, weights = wt)
wls_both <- scpc(wls_fit, d_w, lon = "lon", lat = "lat", cvs = TRUE, nthreads = 1L)
wls_raw <- scpc(wls_fit, d_w, lon = "lon", lat = "lat", cvs = TRUE, weight_benchmark = "raw", nthreads = 1L)
wls_prec <- scpc(wls_fit, d_w, lon = "lon", lat = "lat", cvs = TRUE, weight_benchmark = "precision", nthreads = 1L)
sw <- sqrt(d_w$wt)
d_tilde <- transform(d_w, yt = y * sw, c0 = sw, xt = x * sw)
ols_tilde_res <- scpc(lm(yt ~ 0 + c0 + xt, d_tilde), d_tilde, lon = "lon", lat = "lat", cvs = TRUE, nthreads = 1L)
stopifnot(identical(wls_both$weight_benchmark, "both"),
          max(abs(unname(wls_prec$scpcstats) - unname(ols_tilde_res$scpcstats))) < 1e-10,
          max(abs(wls_both$scpcstats[, "p"] - pmax(wls_raw$scpcstats[, "p"], wls_prec$scpcstats[, "p"]))) < 1e-12,
          max(abs(wls_both$critical_95 - pmax(wls_raw$critical_95, wls_prec$critical_95))) < 1e-12,
          any(grepl("weight_benchmark = both", capture.output(print(wls_both)))),
          any(grepl("Weight benchmark: both", capture.output(summary(wls_both)))))
wls_uncond <- scpc(wls_fit, d_w, lon = "lon", lat = "lat", uncond = TRUE, nthreads = 1L)
stopifnot(identical(wls_uncond$inference, "unconditional"), is.null(wls_uncond$weight_benchmark))
assert_error(scpc(wls_fit, d_w, lon = "lon", lat = "lat", uncond = TRUE, weight_benchmark = "raw", nthreads = 1L), "weight_benchmark")
assert_error(scpc(lm(y ~ x, d_w), d_w, lon = "lon", lat = "lat", weight_benchmark = "raw", nthreads = 1L), "weight_benchmark")
assert_error(scpc(wls_fit, d_w, lon = "lon", lat = "lat", weight_benchmark = "bogus", nthreads = 1L), "weight_benchmark")
d_w0 <- d_w
d_w0$wt[1L] <- 0
assert_error(scpc(lm(y ~ x, d_w0, weights = wt), d_w0, lon = "lon", lat = "lat", nthreads = 1L), "strictly positive")
w_ext_r <- ifelse(seq_len(nrow(d_w)) <= 5L, 1e165, 1e-165)
wls_ext_r <- lm(y ~ x, d_w, weights = w_ext_r)
res_ext_r <- scpc(wls_ext_r, d_w, lon = "lon", lat = "lat", nthreads = 1L)
stopifnot(all(is.finite(res_ext_r$scpcstats)),
          all(is.finite(scpc(wls_ext_r, d_w, lon = "lon", lat = "lat", uncond = TRUE, nthreads = 1L)$scpcstats)))
d_w_units <- transform(d_w, x_big = x * 1e100)
res_ext_units_r <- scpc(lm(y ~ x_big, d_w_units, weights = w_ext_r), d_w_units, lon = "lon", lat = "lat", nthreads = 1L)
stopifnot(max(abs(res_ext_units_r$scpcstats[, c("t", "p")] - res_ext_r$scpcstats[, c("t", "p")])) < 1e-10)
for (u_scale in c(1e-170, 1e170)) {
  d_ws <- transform(d_w, x_s = x * u_scale)
  fit_ws <- lm(y ~ x_s, d_ws, weights = wt)
  res_ws_c <- scpc(fit_ws, d_ws, lon = "lon", lat = "lat", nthreads = 1L)
  res_ws_u <- scpc(fit_ws, d_ws, lon = "lon", lat = "lat", uncond = TRUE, nthreads = 1L)
  stopifnot(max(abs(res_ws_c$scpcstats[, c("t", "p")] - wls_both$scpcstats[, c("t", "p")])) < 1e-10,
            max(abs(res_ws_u$scpcstats[, c("t", "p")] - wls_uncond$scpcstats[, c("t", "p")])) < 1e-10)
}
wls_bad_ne <- wls_fit
wls_bad_ne$residuals <- rev(wls_bad_ne$residuals)
assert_error(scpc(wls_bad_ne, d_w, lon = "lon", lat = "lat", nthreads = 1L), "normal equations")
w_extreme_r <- ifelse(seq_len(nrow(d_w)) <= 5L, 1e308, 1e-320)
# R-devel's lm.wfit computes 0 * sum(weights) = NaN here. Fit the same
# weighted system directly and pass the original weights and raw residuals.
x_extreme <- model.matrix(~x, d_w)
sw_extreme <- sqrt(w_extreme_r)
fit_extreme <- lm.fit(x_extreme * sw_extreme, d_w$y * sw_extreme)
wls_extreme_r <- spatial_fit(
  fit_extreme$coefficients,
  x_extreme,
  fit_extreme$residuals / sw_extreme,
  weights = w_extreme_r,
  data = d_w
)
stopifnot(all(is.finite(scpc(wls_extreme_r, d_w, lon = "lon", lat = "lat", nthreads = 1L)$scpcstats)),
          all(is.finite(scpc(wls_extreme_r, d_w, lon = "lon", lat = "lat", uncond = TRUE, nthreads = 1L)$scpcstats)))
assert_error(svptest(wls_fit, d_w, lon = "lon", lat = "lat", q = 4L, nthreads = 1L), "unweighted")
# Clustered OLS and WLS both reject zero per-site residual sums cleanly.
g_zero <- rep(0:19, each = 2L)
y_zero <- rep(c(0, 2), 20L)
assert_error(scpc(lm(y_zero ~ 1), coords = matrix(g_zero), cluster = g_zero, nthreads = 1L), "degenerate")
assert_error(scpc(lm(y_zero ~ 1, weights = rep(1, 40L)), coords = matrix(g_zero), cluster = g_zero, nthreads = 1L), "degenerate")

# Each site has the same observations, with alternating summation order.
blocked <- c(rep(1.03, 512), rep(0.94, 256))
balanced <- rep(c(blocked, rep(c(1.03, 1.03, 0.94), 256)), 4)
site <- rep(0:7, each = length(blocked))
for (m in list(lm(balanced ~ 1), lm(balanced ~ 1, weights = rep(1, length(site))))) {
  assert_error(scpc(m, coords = matrix(site), cluster = site, nthreads = 1L), "degenerate")
}

d_sep <- transform(d, my_const = 2.5, g_fac = factor(g))
sep_pipe <- do.call(spur, c(list(y ~ 0 + my_const + x, d_sep), opts))
stopifnot(sep_pipe$n_obs == sep_pipe$levels$n_obs, sep_pipe$whitening_rank >= 2L)
assert_error(do.call(spur, c(list(y ~ 0 + g_fac + x, d_sep), opts)), "separable nonzero constant")

# Rank-tolerant and non-formula design= residual SPUR diagnostics.
d_col <- transform(d_w, x_alias = 2.5 * x, g2 = factor(g), g2_dup = factor(g))
res_base <- spurtest_i0resid(y ~ x + g2, d_col, lon = "lon", lat = "lat", q = 4L,
                             nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_col <- spurtest_i0resid(y ~ x + x_alias + g2 + g2_dup, d_col, lon = "lon", lat = "lat", q = 4L,
                            nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_ref_x <- spurtest_i0resid(y ~ x, d_col, lon = "lon", lat = "lat", q = 4L,
                              nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_cols <- spurtest_i0resid("y", d_col, design = c(deparse.level = "x", b = "x_alias"),
                             lon = "lon", lat = "lat", q = 4L,
                             nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
x_mat <- cbind(1, d_col$x)
res_mat <- spurtest_i0resid("y", d_col, design = x_mat, lon = "lon", lat = "lat", q = 4L,
                            nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_df <- spurtest_i0resid("y", d_col, design = data.frame(c = 1, x = d_col$x, row.names = rownames(d_col)), lon = "lon", lat = "lat", q = 4L,
                           nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
x_df_labeled <- data.frame(c = 1, x = d_col$x, row.names = rownames(d_col))[rev(seq_len(nrow(d_col))), , drop = FALSE]
res_df_shuf <- spurtest_i0resid("y", d_col, design = x_df_labeled, lon = "lon", lat = "lat", q = 4L,
                                nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_int_ref <- spurtest_i0resid(y ~ 1, d_col, lon = "lon", lat = "lat", q = 4L,
                                nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
res_empty <- spurtest_i0resid("y", d_col, design = character(0), lon = "lon", lat = "lat", q = 4L,
                              nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
x_wide_r <- cbind(1, matrix(d_col$x, nrow = nrow(d_col), ncol = nrow(d_col)))
res_wide_r <- spurtest_i0resid("y", d_col, design = x_wide_r, lon = "lon", lat = "lat", q = 4L,
                               nrep = 120L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
stopifnot(abs(res_base$lr - res_col$lr) < 1e-11, identical(res_base$pvalue, res_col$pvalue),
          abs(res_cols$lr - res_ref_x$lr) < 1e-11, identical(res_cols$pvalue, res_ref_x$pvalue),
          abs(res_mat$lr - res_ref_x$lr) < 1e-11, identical(res_mat$pvalue, res_ref_x$pvalue),
          abs(res_df$lr - res_ref_x$lr) < 1e-11, identical(res_df$pvalue, res_ref_x$pvalue),
          abs(res_df_shuf$lr - res_ref_x$lr) < 1e-11, identical(res_df_shuf$pvalue, res_ref_x$pvalue),
          abs(res_empty$lr - res_int_ref$lr) < 1e-11, identical(res_empty$pvalue, res_int_ref$pvalue),
          abs(res_wide_r$lr - res_ref_x$lr) < 1e-11, identical(res_wide_r$pvalue, res_ref_x$pvalue))
assert_error(spur(y ~ x + x_alias, d_col, lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "not separately identified")
assert_error(spurtest_i0("y", d_col, design = "x", lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "residual tests")
assert_error(spurtest_i0resid(y ~ x, d_col, design = "x", lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "without")
assert_error(spurtest_i0resid("y", d_col, design = matrix("x", nrow = nrow(d_col), ncol = 1L), lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "numeric")
assert_error(spurtest_i0resid("y", d_col, design = x_mat[-1L, , drop = FALSE], lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "design rows")
assert_error(spurtest_i0resid("y", d_col, design = data.frame(c = 1, x = d_col$x, row.names = paste0("bad_", seq_len(nrow(d_col)))), lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "row names")
x_dup_rn <- x_mat
rownames(x_dup_rn) <- rep("dup", nrow(d_col))
assert_error(spurtest_i0resid("y", d_col, design = x_dup_rn, lon = "lon", lat = "lat", q = 4L, nrep = 40L, nrep_tune = 31L), "row names")
# Confirm positional compatibility of scpc() formal parameters (weight_benchmark appended last).
stopifnot(identical(tail(names(formals(scpc)), 4L), c("landmarks", "landmark_samples", "cv_tolerance", "weight_benchmark")))

# Site-clustered SPUR diagnostics and half-life (uniform 4x duplication & colocation relief)
set.seed(2027)
m_cl <- 24L
d_site <- data.frame(
  site = paste0("s", seq_len(m_cl)),
  a = runif(m_cl, 0, 4),
  b = runif(m_cl, 0, 4),
  x = rnorm(m_cl),
  y = rnorm(m_cl),
  stringsAsFactors = FALSE
)
cl_u_i0 <- spurtest_i0("y", d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L)
cl_u_i1 <- spurtest_i1("y", d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L)
cl_u_i0r <- spurtest_i0resid(y ~ x, d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L)
cl_u_i1r <- spurtest_i1resid(y ~ x, d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L)
cl_s_i1r <- spurtest_i1resid(y ~ x, d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, cluster = "site")
cl_u_hl <- spurhalflife("y", d_site, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L)
cl_u_pt <- spurhalflife_point("y", d_site, 0.5, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L)

d_dup <- d_site[rep(seq_len(m_cl), 4L), ]
rownames(d_dup) <- NULL
assert_error(
  spurtest_i0resid(y ~ x, d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L),
  "co-located|0.03|calibration"
)
cl_d_i0 <- spurtest_i0("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, cluster = "site")
cl_d_i1 <- spurtest_i1("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, cluster = "site")
cl_d_i0r <- spurtest_i0resid(y ~ x, d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, cluster = "site")
cl_d_i1r <- spurtest_i1resid(y ~ x, d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, cluster = "site")
cl_d_des <- spurtest_i0resid("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 200L, seed = 19L, nthreads = 1L, design = "x", cluster = d_dup$site)
cl_d_hl <- spurhalflife("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L, cluster = "site")
cl_d_pt <- spurhalflife_point("y", d_dup, 0.5, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L, cluster = "site")
stopifnot(
  abs(cl_u_i0$lr - cl_d_i0$lr) < 1e-11, identical(cl_u_i0$pvalue, cl_d_i0$pvalue),
  abs(cl_u_i1$lr - cl_d_i1$lr) < 1e-11, identical(cl_u_i1$pvalue, cl_d_i1$pvalue),
  abs(cl_u_i0r$lr - cl_d_i0r$lr) < 1e-11, identical(cl_u_i0r$pvalue, cl_d_i0r$pvalue),
  abs(cl_u_i1r$lr - cl_d_i1r$lr) < 1e-11, identical(cl_u_i1r$pvalue, cl_d_i1r$pvalue),
  abs(cl_s_i1r$lr - cl_d_i1r$lr) < 1e-11, identical(cl_s_i1r$pvalue, cl_d_i1r$pvalue),
  abs(cl_u_i1r$c_ref_norm - cl_d_i1r$c_ref_norm) < 1e-12,
  abs(cl_u_i0r$lr - cl_d_des$lr) < 1e-11, identical(cl_u_i0r$pvalue, cl_d_des$pvalue),
  identical(cl_d_i0r$n_obs, 4L * m_cl), identical(cl_d_i0r$n_sites, m_cl),
  identical(cl_d_hl$n_obs, 4L * m_cl), identical(cl_d_hl$n_sites, m_cl),
  identical(cl_d_pt$n_obs, 4L * m_cl), identical(cl_d_pt$n_sites, m_cl),
  identical(cl_u_pt$pvalue, cl_d_pt$pvalue),
  isTRUE(all.equal(cl_u_hl$hl_ci_lower, cl_d_hl$hl_ci_lower, tolerance = 1e-12)),
  isTRUE(all.equal(cl_u_hl$hl_ci_upper, cl_d_hl$hl_ci_upper, tolerance = 1e-12))
)
d_dup_na <- d_dup
d_dup_na$y[1L] <- NA_real_
cl_na_col <- spurtest_i0resid(y ~ x, d_dup_na, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 40L, seed = 19L, nthreads = 1L, cluster = "site")
cl_na_vec <- spurtest_i0resid(y ~ x, d_dup_na, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 40L, seed = 19L, nthreads = 1L, cluster = d_dup_na$site)
cl_na_fit <- spurtest_i0resid(y ~ x, d_dup_na, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, nrep_tune = 40L, seed = 19L, nthreads = 1L, cluster = d_dup_na$site[-1L])
stopifnot(abs(cl_na_col$lr - cl_na_vec$lr) < 1e-12, abs(cl_na_col$lr - cl_na_fit$lr) < 1e-12, identical(cl_na_col$n_obs, 4L * m_cl - 1L), identical(cl_na_col$n_sites, m_cl))

d_bad_cl <- d_dup
d_bad_cl$a[m_cl + 1L] <- d_bad_cl$a[m_cl + 1L] + 0.25
assert_error(spurtest_i0("y", d_bad_cl, coords_euclidean = c("a", "b"), q = 4L, nrep = 60L, nrep_tune = 31L, cluster = "site"), "constant within each spatial cluster")
assert_error(spurtest_i0("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 60L, nrep_tune = 31L, cluster = "missing_col"), "is missing")
pt_inf_u <- spurhalflife_point("y", d_site, Inf, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L)
pt_inf_d <- spurhalflife_point("y", d_dup, Inf, coords_euclidean = c("a", "b"), q = 4L, nrep = 120L, seed = 19L, nthreads = 1L, cluster = "site")
stopifnot(identical(pt_inf_u$pvalue, pt_inf_d$pvalue), identical(pt_inf_u$accepted, pt_inf_d$accepted))
d_geo_cl <- data.frame(
  site = rep(seq_len(12L), each = 3L),
  lon = rep(seq(-180, 170, length.out = 12L), each = 3L),
  lat = rep(seq(-30, 30, length.out = 12L), each = 3L),
  y = rnorm(36L)
)
d_geo_cl$lon[2L] <- 180
geo_cl_res <- spurtest_i0("y", d_geo_cl, lon = "lon", lat = "lat", cluster = "site", q = 4L, nrep = 60L, nrep_tune = 31L, seed = 7L, nthreads = 1L)
stopifnot(identical(geo_cl_res$n_obs, 36L), identical(geo_cl_res$n_sites, 12L), is.finite(geo_cl_res$lr))

base_1d <- data.frame(s = c(0, 1, 17 / 8), y = c(0, 1, 4))
shift_1d <- transform(base_1d, s = s + 1e15)
stopifnot(isTRUE(all.equal(spurtransform("y", base_1d, coords_euclidean = "s", transformation = "nn", nthreads = 1L)$h_y, c(-1, 1, 3), tolerance = 1e-12)),
          isTRUE(all.equal(spurtransform("y", shift_1d, coords_euclidean = "s", transformation = "nn", nthreads = 1L)$h_y, c(-1, 1, 3), tolerance = 1e-12)))
tr_meta <- attr(spurtransform("y", d, lon = "lon", lat = "lat", transformation = "lbmgls", nthreads = 1L), "spatial_spur")
stopifnot(is.numeric(tr_meta$whitening_rank), tr_meta$whitening_rank >= 2L, identical(tr_meta$distance_units, "meters"))

tr_expr <- spurtransform(log(abs(y) + 1) ~ I(x^2), d, lon = "lon", lat = "lat", nthreads = 1L)
d_manual <- transform(d, logy = log(abs(y) + 1), x2 = x^2)
tr_manual <- spurtransform(logy ~ x2, d_manual, lon = "lon", lat = "lat", nthreads = 1L)
expr_cols <- c("h_log(abs(y) + 1)", "h_I(x^2)")
stopifnot(all(expr_cols %in% colnames(tr_expr)),
          all(is.na(tr_expr[is.na(d$y), expr_cols[1L]])),
          isTRUE(all.equal(unname(as.matrix(tr_expr[expr_cols])),
                           unname(as.matrix(tr_manual[c("h_logy", "h_x2")])), tolerance = 1e-12)))
assert_error(spurtransform(y ~ x + offset(w), d, lon = "lon", lat = "lat"), "offset")

tr_inter <- spurtransform(y ~ x * z, d, lon = "lon", lat = "lat", nthreads = 1L)
d_inter <- transform(d, xz = x * z)
tr_inter_manual <- spurtransform(y ~ x + z + xz, d_inter, lon = "lon", lat = "lat", nthreads = 1L)
inter_cols <- c("h_y", "h_x", "h_z", "h_x:z")
stopifnot(
  all(inter_cols %in% colnames(tr_inter)),
  all(is.na(tr_inter[is.na(d$y), inter_cols])),
  isTRUE(all.equal(
    unname(as.matrix(tr_inter[inter_cols])),
    unname(as.matrix(tr_inter_manual[c("h_y", "h_x", "h_z", "h_xz")])),
    tolerance = 1e-12
  ))
)

stateful <- d[1:40, ]
stateful$y <- stateful$w + stateful$x
stateful$lon[5L] <- NA_real_
stateful$g_fac <- factor(stateful$g)
stateful$g_fac[5L] <- NA
stateful$x[5L] <- 1000
stateful_fml <- y ~ g_fac + scale(x)
stateful_options <- list(lon = "lon", lat = "lat", nthreads = 1L)
stateful_fit <- do.call(spur, c(list(stateful_fml, stateful, q = 4L, nrep = 99L,
                                    nrep_tune = 31L, uncond = TRUE), stateful_options))
stateful_tr <- do.call(spurtransform, c(list(stateful_fml, stateful), stateful_options))
stateful_names <- colnames(stateful_fit$transformed_vars)
stopifnot(identical(tail(names(stateful_tr), length(stateful_names)), stateful_names),
          identical(row.names(stateful_tr), row.names(stateful)),
          all(is.na(stateful_tr[5L, stateful_names])),
          isTRUE(all.equal(as.matrix(stateful_tr[-5L, stateful_names]),
                           stateful_fit$transformed_vars, tolerance = 1e-12)))
full_indicators <- do.call(spurtransform, c(list(y ~ 0 + g_fac, stateful), stateful_options))
stopifnot(identical(tail(names(full_indicators), 8L), c("h_y", paste0("h_g_fac", 1:7))))

cluster_tr <- spurtransform(y ~ scale(x), stateful, transformation = "cluster", clustvar = "g_fac")
cluster_data <- transform(stateful[-5L, ], scaled = as.numeric(scale(x)))
cluster_expected <- spurtransform(c("y", "scaled"), cluster_data, transformation = "cluster", clustvar = "g_fac")
stopifnot(is.na(cluster_tr[["h_scale(x)"]][5L]),
          isTRUE(all.equal(cluster_tr[["h_scale(x)"]][-5L], cluster_expected$h_scaled, tolerance = 1e-12)))

# Some data.frame subclasses, including tibbles, regenerate row names on slicing.
`[.reset_rows_frame` <- function(x, ...) {
  out <- NextMethod()
  if (is.data.frame(out)) rownames(out) <- NULL
  out
}
reset_rows <- data.frame(y = c(1, 9, 4, 11, 8), g = c("a", NA, "a", "b", "b"))
class(reset_rows) <- c("reset_rows_frame", "data.frame")
adjusted <- spurtransform(y ~ 1, reset_rows, transformation = "cluster", clustvar = "g")
stopifnot(identical(adjusted$h_y, c(-1.5, NA_real_, 1.5, 1.5, -1.5)))

for (longitudes in list(c(180 + 2^-45, -180 + 2^-45), c(1e18, -80), c(2^1010, -176))) {
  equivalent <- data.frame(lon = c(longitudes, longitudes[2L] + 1), lat = 0, y = c(0, 2, 8))
  tr <- spurtransform("y", equivalent, lon = "lon", lat = "lat", transformation = "nn", nthreads = 1L)
  stopifnot(identical(tr$h_y, c(-8, -6, 7)))
}

d1d <- data.frame(s = seq(0, 1, length.out = 24L), y = sin(seq(0.2, 2.7, length.out = 24L)))
d1d_rev <- d1d[rev(seq_len(nrow(d1d))), ]
set.seed(81)
z4 <- matrix(rnorm(4L * 25L), nrow = 4L)
t4 <- matrix(rnorm(4L * 80L), nrow = 4L)
d4 <- matrix(rnorm(4L * 80L), nrow = 4L)
zeros4 <- matrix(0, nrow = 4L, ncol = 25L)
for (fn in list(spurtest_i0, spurtest_i1)) {
  assert_error(fn("y", d1d, coords_euclidean = "s", q = 4L, draws = zeros4, tuning_draws = z4, nthreads = 1L),
               "positive column norms")
  assert_error(fn("y", d1d, coords_euclidean = "s", q = 4L, draws = z4, tuning_draws = zeros4, nthreads = 1L),
               "positive column norms")
  a_perm <- fn("y", d1d, coords_euclidean = "s", q = 4L, draws = d4, tuning_draws = t4, nthreads = 1L)
  b_perm <- fn("y", d1d_rev, coords_euclidean = "s", q = 4L, draws = d4, tuning_draws = t4, nthreads = 1L)
  c_big <- fn("y", d1d, coords_euclidean = "s", q = 4L, draws = d4 * 1e170, tuning_draws = t4 * 1e170, nthreads = 1L)
  c_tiny <- fn("y", d1d, coords_euclidean = "s", q = 4L, draws = d4 * 1e-170, tuning_draws = t4 * 1e-170, nthreads = 1L)
  stopifnot(abs(a_perm$lr - b_perm$lr) < 1e-11,
            abs(a_perm$pvalue - b_perm$pvalue) < 1e-12,
            abs(a_perm$ha_parm - b_perm$ha_parm) < 1e-11,
            identical(a_perm$pvalue, c_big$pvalue),
            identical(a_perm$pvalue, c_tiny$pvalue),
            !anyNA(c_big$cvalue),
            !anyNA(c_tiny$cvalue),
            isTRUE(all.equal(a_perm$cvalue[2:3], c_big$cvalue[2:3], tolerance = 1e-12)),
            isTRUE(all.equal(a_perm$cvalue[2:3], c_tiny$cvalue[2:3], tolerance = 1e-12)))
}
stopifnot(!is.null(colnames(p$transformed_vars)), !is.null(rownames(p$transformed_vars)))
w_out <- list()
tuned_25 <- withCallingHandlers(
  spurtest_i0("x", d, lon = "lon", lat = "lat", q = 4L, nrep = 25L, nthreads = 1L),
  warning = function(w) {
    w_out[[length(w_out) + 1L]] <<- conditionMessage(w)
    invokeRestart("muffleWarning")
  }
)
stopifnot(any(grepl("unattainable", w_out)),
          is.numeric(tuned_25$best_tuning_power),
          is.finite(tuned_25$best_tuning_power),
          is.matrix(tuned_25$tuning_evaluations),
          nrow(tuned_25$tuning_evaluations) >= 2L,
          length(tuned_25$worst_mesh_index) == 1L)

u_ov <- seq(0, 1, length.out = 48L)
d_ov <- data.frame(s = (u_ov * 2 - 1) * 0.85e308, y = sin(u_ov * 12))
hl_ov_norm <- spurhalflife("y", d_ov, coords_euclidean = "s", q = 8L, nrep = 4999L, level = 85,
                           seed = 42L, normdist = TRUE, nthreads = 1L)
hl_ov_phys <- withCallingHandlers(
  spurhalflife("y", d_ov, coords_euclidean = "s", q = 8L, nrep = 4999L, level = 85, seed = 42L,
               normdist = FALSE, nthreads = 1L),
  warning = function(w) invokeRestart("muffleWarning")
)
stopifnot(
  is.finite(hl_ov_norm$hl_ci_upper),
  !hl_ov_norm$upper_bound_is_inf,
  is.infinite(hl_ov_phys$hl_ci_upper),
  isTRUE(hl_ov_phys$upper_bound_is_inf),
  !isTRUE(hl_ov_phys$exact_inf$accepted),
  "endpoint_resolution_limit" %in% hl_ov_phys$advisories,
  length(hl_ov_phys$trace$t) >= 20L,
  length(hl_ov_phys$brackets) >= 1L
)

# SVP stability test (svptest) and variation scale (svpscale)
binfo <- spatial_build_info()
stopifnot(identical(binfo$spec_version, "0.9.0"),
          identical(binfo$scpc_api_version, 10L),
          identical(binfo$spur_api_version, 7L),
          identical(binfo$svp_api_version, 1L))

set.seed(2025)
caller_seed_svp <- .Random.seed
svp_fit <- lm(y ~ x + w, d)
svp_auto <- svptest(svp_fit, d, lon = "lon", lat = "lat", nthreads = 1L)
stopifnot(
  inherits(svp_auto, "spatial_svp_test"),
  svp_auto$q_auto,
  svp_auto$q >= 2L,
  svp_auto$q <= 50L,
  length(svp_auto$statistic) == 3L,
  nrow(svp_auto$stats) == 3L,
  nrow(svp_auto$q_search) >= 2L,
  identical(caller_seed_svp, .Random.seed)
)
svp_fixed <- svptest(svp_fit, d, lon = "lon", lat = "lat", q = 6L, parm = c("x", "w"), nthreads = 1L)
stopifnot(
  !svp_fixed$q_auto,
  svp_fixed$q == 6L,
  identical(svp_fixed$coef_names, c("x", "w")),
  length(svp_fixed$eigenvalues) == 6L,
  any(grepl("SVP stability test", capture.output(print(svp_fixed)))),
  any(grepl("Diameter:", capture.output(summary(svp_fixed))))
)
d_cl <- transform(d, lon = -104 + g * 1.1, lat = 32 + g * 0.7)
svp_clust <- svptest(lm(y ~ x + w, d_cl), d_cl, lon = "lon", lat = "lat", cluster = "g", q = 4L, nthreads = 1L)
stopifnot(svp_clust$n_sites == 7L, svp_clust$q == 4L)
svp_nys <- svptest(svp_fit, d, lon = "lon", lat = "lat", q = 5L, method = "nystrom",
                   landmarks = 30L, landmark_samples = 4L, nthreads = 1L)
stopifnot(
  svp_nys$method == "nystrom",
  "nystrom_approximation" %in% svp_nys$advisories,
  identical(svp_nys$landmarks, 30L),
  identical(svp_nys$landmark_samples, 4L),
  any(grepl("Nystrom approximation:", capture.output(print(svp_nys))))
)

# Error checks: duplicate parm and n_sites < 3 must fail clearly.
dup_err <- tryCatch({
  svptest(svp_fit, d, lon = "lon", lat = "lat", parm = c("x", "x"))
  FALSE
}, error = function(e) grepl("duplicate", conditionMessage(e), ignore.case = TRUE))
small_err <- tryCatch({
  svptest(lm(y ~ x, d[1:2, ]), d[1:2, ], lon = "lon", lat = "lat")
  FALSE
}, error = function(e) grepl("at least 3", conditionMessage(e)))
stopifnot(dup_err, small_err)

# Auto-q, Nystrom, and unconverged warning in svpscale
sc_auto <- svpscale(svp_fit, d, lon = "lon", lat = "lat", parm = "x", nrep = 600L, seed = 42L, nthreads = 1L)
sc_nys <- svpscale(svp_fit, d, lon = "lon", lat = "lat", q = 5L, parm = "x", method = "nystrom",
                   landmarks = 30L, landmark_samples = 4L, nrep = 600L, seed = 42L, nthreads = 1L)
sc_unconv <- NULL
warn_seen <- FALSE
withCallingHandlers({
  sc_unconv <- svpscale(svp_fit, d, lon = "lon", lat = "lat", q = 5L, parm = "x",
                        nrep = 500L, max_iter = 1L, seed = 42L, nthreads = 1L)
}, warning = function(w) {
  if (grepl("did not reach full convergence", conditionMessage(w))) warn_seen <<- TRUE
  invokeRestart("muffleWarning")
})
stopifnot(
  sc_auto$q_auto, sc_auto$q >= 2L, sc_auto$q <= 50L,
  identical(sc_nys$landmarks, 30L),
  any(grepl("Nystrom approximation:", capture.output(print(sc_nys)))),
  warn_seen, !sc_unconv$converged
)

sc1 <- svpscale(svp_fit, d, lon = "lon", lat = "lat", q = 6L, parm = "x",
                nrep = 5000L, seed = 42L, reference_distance = 500000, nthreads = 1L)
stopifnot(
  inherits(sc1, "spatial_svp_scale"),
  sc1$q == 6L,
  sc1$converged,
  length(sc1$multipliers) == 100L,
  abs(sc1$sigma_delta_beta - sc1$kappa_unit * sqrt(500000 / sc1$diameter)) < 1e-12,
  abs(sc1$kappa_phys - sc1$kappa_unit / sqrt(sc1$diameter)) < 1e-12,
  identical(caller_seed_svp, .Random.seed),
  any(grepl("SVP variation scale", capture.output(print(sc1)))),
  any(grepl("Max constraint violation:", capture.output(summary(sc1))))
)
sc_reused_obj <- svpscale(svp_fit, d, lon = "lon", lat = "lat", parm = "x",
                          multipliers = sc1, reference_distance = 500000, nthreads = 1L)
sc_reused_vec <- svpscale(svp_fit, d, lon = "lon", lat = "lat", q = 6L, parm = "x",
                          multipliers = sc1$multipliers, reference_distance = 500000, nthreads = 1L)
reused_summary <- capture.output(summary(sc_reused_obj))
map_err <- tryCatch({
  svpscale(svp_fit, transform(d, lon = lon + 0.1), lon = "lon", lat = "lat", multipliers = sc1)
  FALSE
}, error = function(e) grepl("different spatial map", conditionMessage(e)))
stopifnot(
  max(abs(sc_reused_obj$kappa_unit - sc1$kappa_unit)) < 1e-12,
  max(abs(sc_reused_vec$kappa_unit - sc1$kappa_unit)) < 1e-12,
  identical(sc_reused_obj$iterations, 0L),
  !any(grepl("NaN", reused_summary)),
  map_err
)

if (requireNamespace("fixest", quietly = TRUE)) {
  fe_fit <- fixest::feols(y ~ x | g | u ~ z, d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  svp_fe <- svptest(fe_fit, d, lon = "lon", lat = "lat", q = 4L, nthreads = 1L)
  sc_fe <- svpscale(fe_fit, d, lon = "lon", lat = "lat", q = 4L, nrep = 2000L, seed = 7L, nthreads = 1L)
  stopifnot(svp_fe$estimator == "2sls", sc_fe$estimator == "2sls",
            length(svp_fe$statistic) == 2L, length(sc_fe$kappa_unit) == 2L)
  # Absorbed FE matches explicit dummy-variable lm() on within-demeaned x.
  fe_ols <- fixest::feols(y ~ x | g, d, demeaned = TRUE, data.save = TRUE, notes = FALSE)
  d_within <- transform(d[!is.na(d$y), ], x_within = x - ave(x, g))
  dum_ols <- lm(y ~ x_within + factor(g), d_within)
  t_fe <- svptest(fe_ols, d, lon = "lon", lat = "lat", parm = "x", q = 4L, nthreads = 1L)
  t_dum <- svptest(dum_ols, d_within, lon = "lon", lat = "lat", parm = "x_within", q = 4L, nthreads = 1L)
  stopifnot(max(abs(t_fe$statistic - t_dum$statistic)) < 1e-12,
            max(abs(t_fe$pvalue - t_dum$pvalue)) < 1e-10)
}

# GC torture smoke test for R PROTECT/UNPROTECT LIFO safety on SCPC WLS, clustered SPUR, and SVP wrappers
gctorture(TRUE)
gc_ok <- FALSE
tryCatch({
  invisible(scpc(wls_fit, d_w, lon = "lon", lat = "lat", nthreads = 1L))
  invisible(spurtest_i0resid(y ~ x, d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 60L, nrep_tune = 31L, seed = 19L, nthreads = 1L, cluster = "site"))
  invisible(spurhalflife("y", d_dup, coords_euclidean = c("a", "b"), q = 4L, nrep = 60L, seed = 19L, nthreads = 1L, cluster = "site"))
  invisible(spurhalflife_point("y", d_dup, 0.5, coords_euclidean = c("a", "b"), q = 4L, nrep = 60L, seed = 19L, nthreads = 1L, cluster = "site"))
  invisible(svptest(svp_fit, d, lon = "lon", lat = "lat", q = 4L, nthreads = 1L))
  invisible(svpscale(svp_fit, d, lon = "lon", lat = "lat", q = 4L, nrep = 600L, seed = 11L, nthreads = 1L))
  gc_ok <- TRUE
}, finally = {
  gctorture(FALSE)
})
stopifnot(gc_ok)

# H3 & H4: Exact padded response column name lookup and recursive NA checks on list cluster labels.
d_pad <- transform(d_w, check.names = FALSE)
d_pad[[" y "]] <- sin(seq_len(nrow(d_pad)) / 7)
d_pad$copy <- d_pad[[" y "]]
pad_res <- spurtest_i1resid(" y ", d_pad, design = "x", coords_euclidean = c("lon", "lat"), q = 3L, nrep = 60L, nrep_tune = 31L, seed = 19L, nthreads = 1L)
copy_res <- spurtest_i1resid("copy", d_pad, design = "x", coords_euclidean = c("lon", "lat"), q = 3L, nrep = 60L, nrep_tune = 31L, seed = 19L, nthreads = 1L)
stopifnot(abs(pad_res$lr - copy_res$lr) < 1e-12)
bad_list_cluster <- as.list(seq_len(nrow(d_pad)))
bad_list_cluster[[1L]] <- c("x", NA)
assert_error(
  spurtest_i1resid("y", d_pad, design = "x", coords_euclidean = c("lon", "lat"), cluster = bad_list_cluster, q = 3L, nrep = 60L, nrep_tune = 31L, seed = 19L, nthreads = 1L),
  "nonmissing cluster label"
)

cat("R installed integration checks passed\n")

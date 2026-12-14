library(spatialSpur)

d <- read.csv("common.csv")
q <- 6L
nrep <- 400L
read_draws <- function(file, rows) {
  matrix(readBin(file, "double", n = rows * nrep, size = 8L, endian = "little"),
         nrow = rows, byrow = TRUE)
}
normals <- read_draws("diagnostics.bin", 2L * q)
geo <- list(lon = "lon", lat = "lat", nthreads = 1L, backend = "rust")
p <- do.call(spur, c(list(y ~ x + x2, d, q = q, draws = normals[1:q, ],
                         tuning_draws = normals[q + (1:q), ], cvs = TRUE), geo))
p_seeded <- do.call(spur, c(list(y ~ x + x2, d, q = q, nrep = 400L, nrep_tune = 250L,
                                seed = 42L, cvs = TRUE), geo))
stopifnot(p$levels$backend == "rust")
fit_rows <- function(fit, phase, case) {
  b <- cbind(fit$scpcstats, fit$critical_95)
  labels <- sub("^\\(Intercept\\)$", "_cons", rownames(b))
  data.frame(case = case, stage = phase, term = labels, n = fit$n_obs, q = fit$q,
             coef = b[, 1], se = b[, 2], t = b[, 3], p = b[, 4],
             lo = b[, 5], hi = b[, 6], cv = b[, 7])
}
cl <- read.csv("clustered.csv")
cl_fit <- do.call(scpc, c(list(lm(y ~ x, cl), cl, cluster = "cl"), geo))
ny_fit <- do.call(scpc, c(list(lm(y ~ x + x2, d), d, method = "nystrom",
                               landmarks = 40L, landmark_samples = 4L, large_n_seed = 7L), geo))
wls <- lm(y ~ 0 + x + x2 + factor(g) + factor(h), d, weights = wt)
wls_fit <- do.call(
  scpc,
  c(list(wls, d, ncoef = 2L, weight_benchmark = "precision"), geo)
)
fits <- list(
  fit_rows(p$levels, "levels", "common"),
  fit_rows(p$transformed, "adjusted", "common"),
  fit_rows(p_seeded$levels, "levels", "common_seeded"),
  fit_rows(p_seeded$transformed, "adjusted", "common_seeded"),
  fit_rows(cl_fit, "levels", "clustered"),
  fit_rows(ny_fit, "levels", "nystrom_geo"),
  fit_rows(wls_fit, "levels", "wls_indicators")
)
cv_rows <- function(fit, phase) {
  m <- fit$scpccvs
  labels <- sub("^\\(Intercept\\)$", "_cons", rownames(m))
  data.frame(stage = phase, term = labels, cv32 = m[, 1], cv10 = m[, 2], cv05 = m[, 3], cv01 = m[, 4])
}
write.csv(rbind(cv_rows(p$levels, "levels"), cv_rows(p$transformed, "adjusted")), "cvs-r.csv", row.names = FALSE)
lh <- do.call(spurhalflife, c(list("y", d, q = q, draws = read_draws("halflife.bin", q),
                                  normdist = TRUE), geo))
lh_raw <- do.call(spurhalflife, c(list("y", d, q = q, draws = read_draws("halflife.bin", q),
                                      normdist = FALSE), geo))
lh_seeded <- do.call(spurhalflife, c(list("y", d, q = q, nrep = 400L, seed = 42L,
                                         normdist = TRUE), geo))
lh_pt <- do.call(spurhalflife_point, c(list("y", d, h0 = 0.25, q = q, nrep = 400L, seed = 42L,
                                            normdist = TRUE), geo))
diagnostic <- do.call(rbind, c(
  lapply(p$tests, function(test) {
    data.frame(test = test$test, statistic = test$LR, p = test$pvalue, ha = test$ha_parm,
               cv01 = test$cvalue[1], cv05 = test$cvalue[2], cv10 = test$cvalue[3])
  }),
  lapply(p_seeded$tests, function(test) {
    data.frame(test = paste0(test$test, "_seeded"), statistic = test$LR, p = test$pvalue,
               ha = test$ha_parm, cv01 = test$cvalue[1], cv05 = test$cvalue[2],
               cv10 = test$cvalue[3])
  })
))
write.csv(diagnostic, "diagnostics-r.csv", row.names = FALSE)
write.csv(data.frame(lh$components), "halflife-r.csv", row.names = FALSE)
write.csv(data.frame(lh_raw$components), "halflife_raw-r.csv", row.names = FALSE)
write.csv(data.frame(lh_seeded$components), "halflife_seeded-r.csv", row.names = FALSE)
write.csv(data.frame(p = lh_pt$pvalue), "halflife_pt-r.csv", row.names = FALSE)
tr_nn <- do.call(spurtransform, c(list(~y, d, transformation = "nn"), geo))
tr_iso <- do.call(spurtransform, c(list(~y, d, transformation = "iso", radius = 500000), geo))
tr_cl <- spurtransform(~y, cl, transformation = "cluster", clustvar = "cl", nthreads = 1L, backend = "rust")
write.csv(data.frame(h_y = tr_nn$h_y), "tr_nn_r.csv", row.names = FALSE)
write.csv(data.frame(h_y = tr_iso$h_y), "tr_iso_r.csv", row.names = FALSE)
write.csv(data.frame(h_y = tr_cl$h_y), "tr_cl_r.csv", row.names = FALSE)

svp_ols <- lm(y ~ x + x2, d)
svp_auto <- do.call(svptest, c(list(svp_ols, d), geo))
svp_q6 <- do.call(svptest, c(list(svp_ols, d, q = q), geo))
svp_ny <- do.call(svptest, c(list(svp_ols, d, q = q, method = "nystrom",
                                  landmarks = 40L, landmark_samples = 4L, large_n_seed = 7L), geo))
svp_cl_ols <- lm(y ~ x, cl)
svp_cl <- do.call(svptest, c(list(svp_cl_ols, cl, cluster = "cl", q = 4L), geo))
svp_rows <- function(res, case) {
  labels <- sub("^\\(Intercept\\)$", "_cons", res$coef_names)
  data.frame(
    case = case,
    term = labels,
    statistic = res$stats$statistic,
    pvalue = res$stats$pvalue,
    cv_10 = res$stats$cv_10,
    cv_05 = res$stats$cv_05,
    cv_01 = res$stats$cv_01,
    q = res$q
  )
}
write.csv(rbind(
  svp_rows(svp_auto, "common_auto"),
  svp_rows(svp_q6, "common_q6"),
  svp_rows(svp_ny, "nystrom_geo"),
  svp_rows(svp_cl, "clustered")
), "svptest-r.csv", row.names = FALSE)

sc_q6 <- do.call(svpscale, c(list(svp_ols, d, q = q, seed = 42L, nrep = 5000L,
                                  reference_distance = 1000000), geo))
sc_ny <- do.call(svpscale, c(list(svp_ols, d, q = q, seed = 42L, nrep = 1500L,
                                  reference_distance = 1000000, method = "nystrom",
                                  landmarks = 40L, landmark_samples = 4L, large_n_seed = 7L), geo))
sc_cl <- do.call(svpscale, c(list(svp_cl_ols, cl, cluster = "cl", q = 4L, seed = 42L, nrep = 1500L), geo))
sc_rows <- function(res, case) {
  data.frame(
    case = case,
    term = sub("^\\(Intercept\\)$", "_cons", res$coef_names),
    kappa_unit = res$stats$kappa_unit,
    kappa_phys = res$stats$kappa_phys,
    sigma_delta_beta = res$stats$sigma_delta_beta,
    psi_hat = res$stats$psi_hat,
    q = res$q
  )
}
write.csv(rbind(
  sc_rows(sc_q6, "common_q6"),
  sc_rows(sc_ny, "nystrom_geo"),
  sc_rows(sc_cl, "clustered")
), "svpscale-r.csv", row.names = FALSE)
write.csv(data.frame(m = sc_q6$multipliers), "svpscale_mult-r.csv", row.names = FALSE)

if (file.exists("chetty-cases.csv")) {
  cases <- read.csv("chetty-cases.csv")
  for (key in unique(cases$term)) {
    frame <- cases[cases$term == key, ]
    coords <- as.matrix(frame[c("lon", "lat")])
    a <- scpc(lm(y ~ 0 + x, frame), coords = coords, geographic = TRUE, nthreads = 1L)
    tr <- do.call(spurtransform, c(list(y ~ x, frame), geo))
    b <- scpc(lm(h_y ~ 0 + h_x, tr), coords = coords, geographic = TRUE, nthreads = 1L)
    rownames(b$scpcstats) <- "x"
    fits <- c(fits, list(fit_rows(a, "levels", key), fit_rows(b, "adjusted", key)))
  }
}
write.csv(do.call(rbind, fits), "scpc-r.csv", row.names = FALSE)
cat("R parity completed\n")

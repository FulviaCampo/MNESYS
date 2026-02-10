# 
# Script by Fulvia Campo — Continuous Risk Scoring
# Train on Training Cohort (NC-only) using the TOP-3 unimodal features selected
# by previous forward-greedy stacking; apply to Test Cohort
#
# LABEL: 1=NC, 2=SCZ
# ---------------------------------------------------------------------

suppressPackageStartupMessages({
  library(R.matlab)
  library(dplyr)
  library(tibble)
  library(readr)
  library(stringr)
  library(stats)
  library(e1071)    
  library(ggplot2)
  library(pROC)
  library(tidyr)
  library(mvtnorm)  
  library(mclust)   
})

# Config
train_mat_paths <- c(
  "/link/to/your/workspace/UNIBA1_Volume.mat",
  "/link/to/your/workspace/UNIBA1_2B.mat",
  "/link/to/your/workspace/UNIBA1_Faces_Neut.mat"
)
test_mat_paths <- c(
  "/link/to/your/workspace/UNIBA2_Volume.mat",
  "/link/to/your/workspace/UNIBA2_2B.mat",
  "/link/to/your/workspace/UNIBA2_Faces_Neut.mat"
)

# Tags MUST follow the same order as the paths above
block_tags <- c("Volume", "2Back", "FacesNeut")
stopifnot(length(train_mat_paths) == 3,
          length(test_mat_paths)  == 3,
          length(block_tags)      == 3)

# Which risk models to compute
use_mahalanobis <- FALSE
use_gmm         <- FALSE
use_ocsvm       <- TRUE

output_dir     <- "/link/to/your/output/directory"
feature_set_id <- paste(block_tags, collapse = "+")

# Covariate handling / per-block scaling
regress_covariates <- TRUE
equalize_blocks    <- TRUE

# PCA
use_pca      <- TRUE
pca_var_keep <- 0.90   # keep enough PCs to explain ~90% variance

# One-Class SVM (NC-only training)
ocsvm_nu    <- 0.05
ocsvm_gamma <- "median"  # "scale" or "median" (median heuristic)

# Thresholds learned on TRAIN
learn_thresholds   <- TRUE
ocsvm_nc_quantile  <- 0.95  # NC percentile for OCSVM decision threshold

# Utilities
stop_quietly <- function(msg) stop(msg, call. = FALSE)

# Case-insensitive field extractor for readMat lists
get_field <- function(M, candidates) {
  nms <- names(M); if (is.null(nms)) return(NULL)
  nms_norm <- toupper(nms); cand_norm <- toupper(candidates)
  hit <- match(cand_norm, nms_norm); hit <- hit[!is.na(hit)]
  if (length(hit) == 0) return(NULL)
  M[[ hit[1] ]]
}

# Robust coercions
.vec_ch  <- function(x) { if (is.null(x)) return(character(0)); if (is.list(x)) return(unlist(x, TRUE, FALSE)); as.character(x) }
.vec_num <- function(x) { if (is.null(x)) return(numeric(0));   if (is.list(x)) return(as.numeric(unlist(x, TRUE, FALSE))); as.numeric(x) }

# Covariate matrix coercion with VERY robust guards
.as_matrix_cov <- function(Cov, n_rows_expected = NULL) {
  if (is.null(Cov)) return(NULL)
  safe_num <- function(x) suppressWarnings(as.numeric(x))
  to_mat <- function(X) {
    if (is.null(X)) return(NULL)
    if (is.matrix(X)) return(X)
    if (is.data.frame(X)) return(as.matrix(X))
    if (is.atomic(X))    return(matrix(safe_num(X), ncol = 1))
    if (is.list(X)) {
      cols <- lapply(X, function(col) safe_num(unlist(col, recursive = TRUE, use.names = FALSE)))
      lens <- vapply(cols, length, integer(1))
      if (length(cols) > 0 && length(unique(lens)) == 1 && unique(lens)[1] > 0) {
        return(do.call(cbind, cols))
      }
      if (length(X) == 1L) {
        inner <- X[[1]]
        if (is.matrix(inner)) return(inner)
        if (is.data.frame(inner)) return(as.matrix(inner))
        if (is.atomic(inner)) return(matrix(safe_num(inner), ncol = 1))
      }
      if (!is.null(n_rows_expected)) {
        for (elem in X) {
          if (is.matrix(elem) && nrow(elem) == n_rows_expected) return(elem)
          if (is.data.frame(elem) && nrow(elem) == n_rows_expected) return(as.matrix(elem))
        }
      }
    }
    suppressWarnings(as.matrix(X))
  }
  M <- tryCatch(to_mat(Cov), error = function(e) NULL)
  if (is.null(M)) return(NULL)
  if (!is.null(n_rows_expected)) {
    if (nrow(M) != n_rows_expected && ncol(M) == n_rows_expected) M <- t(M)
    if (nrow(M) != n_rows_expected) {
      message(sprintf("[WARN] Cov rows (%d) != expected (%d). Dropping Cov for this block.",
                      nrow(M), n_rows_expected))
      return(NULL)
    }
  }
  mode(M) <- "numeric"
  M
}

# TRAIN/TEST cleaning before PCA: impute NAs from TRAIN median, drop zero-var
sanitize_pair <- function(Xtr, Xte, var_eps = 1e-12) {
  stopifnot(ncol(Xtr) == ncol(Xte))
  Xtr[!is.finite(Xtr)] <- NA_real_
  Xte[!is.finite(Xte)] <- NA_real_
  all_na_tr <- apply(Xtr, 2, function(col) all(is.na(col)))
  if (any(all_na_tr)) {
    message("[INFO] Dropping ", sum(all_na_tr), " all-NA TRAIN columns")
    Xtr <- Xtr[, !all_na_tr, drop = FALSE]
    Xte <- Xte[, !all_na_tr, drop = FALSE]
  }
  med_tr <- apply(Xtr, 2, function(col) {
    m <- suppressWarnings(stats::median(col, na.rm = TRUE))
    if (!is.finite(m)) 0 else m
  })
  na_tr_before <- sum(is.na(Xtr)); na_te_before <- sum(is.na(Xte))
  for (j in seq_len(ncol(Xtr))) {
    idx_tr <- which(is.na(Xtr[, j])); if (length(idx_tr)) Xtr[idx_tr, j] <- med_tr[j]
    idx_te <- which(is.na(Xte[, j])); if (length(idx_te)) Xte[idx_te, j] <- med_tr[j]
  }
  v_tr <- apply(Xtr, 2, stats::var)
  zero_var <- which(!is.finite(v_tr) | v_tr < var_eps)
  if (length(zero_var)) {
    message("[INFO] Dropping ", length(zero_var), " ~zero-variance TRAIN columns")
    keep <- setdiff(seq_len(ncol(Xtr)), zero_var)
    Xtr <- Xtr[, keep, drop = FALSE]
    Xte <- Xte[, keep, drop = FALSE]
  }
  message("[INFO] Imputed NA - TRAIN: ", na_tr_before, " → ", sum(is.na(Xtr)),
          " | TEST: ", na_te_before, " → ", sum(is.na(Xte)))
  if (ncol(Xtr) == 0) stop("[INFO] No features left after cleaning.", call. = FALSE)
  list(Xtr = Xtr, Xte = Xte)
}

# One-Class SVM preproc: force finite and drop ~zero-variance
prep_for_ocsvm <- function(X, var_eps = 1e-12, label = "NC") {
  X[!is.finite(X)] <- 0
  v <- apply(X, 2, stats::var)
  keep <- which(is.finite(v) & v > var_eps)
  if (length(keep) == 0) stop(sprintf("[INFO] No features with variance > %.e after cleaning.", var_eps), call. = FALSE)
  if (length(keep) < ncol(X)) {
    message(sprintf("[INFO] Dropping %d ~zero-variance columns for %s set", ncol(X) - length(keep), label))
  }
  list(X = X[, keep, drop = FALSE], keep = keep)
}

# Median heuristic for gamma (RBF kernel)
median_gamma <- function(X) {
  n <- nrow(X)
  take <- if (n > 2000) sample.int(n, 2000) else seq_len(n)
  D <- as.matrix(dist(X[take, , drop=FALSE]))^2
  m <- stats::median(D[upper.tri(D)], na.rm = TRUE)
  if (!is.finite(m) || m <= 0) return(1 / ncol(X))
  1 / m
}

read_block <- function(path) {
  M <- readMat(path)
  get_field <- function(M, candidates) {
    nms <- names(M); if (is.null(nms)) return(NULL)
    nms_norm <- toupper(nms); cand_norm <- toupper(candidates)
    hit <- match(cand_norm, nms_norm); hit <- hit[!is.na(hit)]
    if (length(hit) == 0) return(NULL)
    M[[ hit[1] ]]
  }
  ids_raw   <- get_field(M, c("ID"))
  X_raw     <- get_field(M, c("Cog","COG","X","DATA"))
  xnames    <- get_field(M, c("CogNames","COGNAMES","FeatureNames","NAMES"))
  label_raw <- get_field(M, c("LABEL","Label","Y","GROUP"))
  cov_raw   <- get_field(M, c("Cov","COV","Covariates","COVARIATES"))
  covnames  <- get_field(M, c("CovNames","COVNAMES","CovariateNames","COVARIATENAMES"))
  
  ids <- .vec_ch(ids_raw)
  if (length(ids) == 0) stop(sprintf("[INFO] '%s': ID field missing/empty.", basename(path)), call. = FALSE)
  
  # robust X (feature matrix)
  to_matrix_data <- function(X, n_rows_expected) {
    if (is.null(X)) stop(sprintf("[INFO] '%s': data field (Cog/X/DATA) missing.", basename(path)), call. = FALSE)
    if (is.matrix(X)) return(X)
    if (is.data.frame(X)) return(as.matrix(X))
    if (is.atomic(X)) return(matrix(as.numeric(X), ncol = 1))
    if (is.list(X)) {
      cols <- lapply(X, function(col) as.numeric(unlist(col, recursive = TRUE, use.names = FALSE)))
      lens <- vapply(cols, length, integer(1))
      if (length(cols) > 0 && length(unique(lens)) == 1 && unique(lens)[1] > 0) {
        return(do.call(cbind, cols))
      }
      if (length(X) == 1L) {
        inner <- X[[1]]
        if (is.matrix(inner)) return(inner)
        if (is.data.frame(inner)) return(as.matrix(inner))
        if (is.atomic(inner)) return(matrix(as.numeric(inner), ncol = 1))
      }
      for (elem in X) {
        if (is.matrix(elem) && nrow(elem) == n_rows_expected) return(elem)
        if (is.data.frame(elem) && nrow(elem) == n_rows_expected) return(as.matrix(elem))
      }
    }
    suppressWarnings(as.matrix(X))
  }
  
  Xmat <- to_matrix_data(X_raw, n_rows_expected = length(ids))
  if (nrow(Xmat) != length(ids) && ncol(Xmat) == length(ids)) Xmat <- t(Xmat)
  if (nrow(Xmat) != length(ids)) {
    stop(sprintf("[INFO] '%s': rows(X)=%d but length(ID)=%d.", basename(path), nrow(Xmat), length(ids)), call. = FALSE)
  }
  
  # robust labels
  y <- .vec_num(label_raw)
  if (length(y) != length(ids) && !is.null(label_raw) && is.matrix(label_raw)) {
    L <- label_raw
    if (nrow(L) == length(ids) && ncol(L) == 1) y <- as.numeric(L[, 1])
    else if (ncol(L) == length(ids) && nrow(L) == 1) y <- as.numeric(L[1, ])
    else {
      Lt <- t(L)
      if (nrow(Lt) == 1 && ncol(Lt) == length(ids)) y <- as.numeric(Lt[1, ])
      if (ncol(Lt) == 1 && nrow(Lt) == length(ids)) y <- as.numeric(Lt[, 1])
    }
  }
  if (length(y) != length(ids)) {
    stop(sprintf("[INFO] In '%s': label length=%d, ID length=%d.", basename(path), length(y), length(ids)), call. = FALSE)
  }
  
  CovNames <- .vec_ch(covnames)
  Cov <- tryCatch(
    .as_matrix_cov(cov_raw, n_rows_expected = length(ids)),
    error = function(e) {
      message(sprintf("[WARN] '%s': could not coerce Cov (%s). Using NULL.", basename(path), e$message))
      NULL
    }
  )
  
  message(sprintf("[READ|%s] X: %d×%d | Cov: %s",
                  basename(path), nrow(Xmat), ncol(Xmat),
                  ifelse(is.null(Cov), "NULL", paste0(nrow(Cov),"×",ncol(Cov)))))
  
  list(
    X        = Xmat,
    names    = .vec_ch(xnames),
    id       = ids,
    y        = as.numeric(y),
    Cov      = Cov,
    CovNames = CovNames
  )
}

# Match requested covariates by name
match_covariates <- function(Cov, CovNames, cov_to_use, allow_partial = TRUE) {
  if (length(cov_to_use) == 0 || is.null(Cov) || is.null(CovNames)) return(NULL)
  norm <- function(v) toupper(gsub("[_[:space:]]+", "", as.vector(v)))
  want_raw <- cov_to_use
  have_raw <- .vec_ch(CovNames)
  want <- norm(want_raw); have <- norm(have_raw)
  idx <- match(want, have)
  message("[INFO] want=", paste(want_raw, collapse=","), "  | have=", paste(ifelse(length(have_raw)==0, "<none>", have_raw), collapse=","))
  if (any(is.na(idx))) {
    miss <- want_raw[is.na(idx)]
    if (!allow_partial) stop_quietly(paste0("Requested covariate(s) not found: ", paste(miss, collapse = ", "))) else {
      message("[WARN] Missing in this block: ", paste(miss, collapse=","))
      want_raw <- want_raw[!is.na(idx)]; idx <- idx[!is.na(idx)]
    }
  }
  if (length(idx) == 0) return(NULL)
  dplyr::as_tibble(Cov[, idx, drop = FALSE]) %>% rlang::set_names(want_raw)
}

# Covariate regression per feature
residualize_matrix <- function(X, Cov_df, context_label = "") {
  if (is.null(Cov_df) || ncol(Cov_df) == 0) return(X)
  X <- as.matrix(X)
  Cov_df <- as.data.frame(Cov_df)
  if (nrow(Cov_df) != nrow(X)) {
    if (ncol(Cov_df) == nrow(X) && nrow(Cov_df) < ncol(Cov_df)) {
      Cov_df <- as.data.frame(t(as.matrix(Cov_df)))
    }
  }
  if (nrow(Cov_df) != nrow(X)) {
    stop(paste0("[ERROR] nrow(Cov_df) != nrow(X) in ", context_label,
                ". Got ", nrow(Cov_df), " vs ", nrow(X), "."), call. = FALSE)
  }
  N <- nrow(X)
  cc_cov <- complete.cases(Cov_df)
  if (!any(cc_cov)) {
    message("[WARN] No complete covariate rows in ", context_label, ". Skipping residualization.")
    return(X)
  }
  Xout <- matrix(NA_real_, nrow = N, ncol = ncol(X))
  for (j in seq_len(ncol(X))) {
    y <- X[, j]
    cc <- cc_cov & !is.na(y)
    if (sum(cc) < 3) { Xout[, j] <- y; next }
    Cov_cc_j <- Cov_df[cc, , drop = FALSE]
    MM_j <- model.matrix(~ . , data = Cov_cc_j)
    fit <- tryCatch(lm.fit(x = MM_j, y = y[cc]), error = function(e) NULL)
    if (is.null(fit) || is.null(fit$coefficients)) { Xout[, j] <- y; next }
    pred <- rep(NA_real_, N); pred[cc] <- as.numeric(MM_j %*% fit$coefficients)
    res <- y; idx <- which(!is.na(pred)); res[idx] <- y[idx] - pred[idx]
    Xout[, j] <- res
  }
  Xout
}

fit_scaler   <- function(X) list(mu = colMeans(X), sd = apply(X, 2, sd))
apply_scaler <- function(X, scaler) {
  sd_safe <- ifelse(scaler$sd == 0 | is.na(scaler$sd), 1, scaler$sd)
  sweep(sweep(X, 2, scaler$mu, "-"), 2, sd_safe, "/")
}

fit_pca_keep <- function(X, var_keep = 0.95) {
  pr <- prcomp(X, center = FALSE, scale. = FALSE)
  ve <- cumsum(pr$sdev^2) / sum(pr$sdev^2)
  k  <- which(ve >= var_keep)[1]
  pr$k_keep <- ifelse(is.na(k), ncol(pr$x), k)
  pr
}
project_pca <- function(X, pr) X %*% pr$rotation[, seq_len(pr$k_keep), drop = FALSE]

# Mahalanobis risk
mahalanobis_risk <- function(X, X_HC, ridge = 1e-3) {
  cw <- try(cov.wt(X_HC, method = "ML"), silent = TRUE)
  if (inherits(cw, "try-error")) { S <- stats::cov(X_HC); mu <- colMeans(X_HC) } else { S <- cw$cov; mu <- cw$center }
  p <- ncol(S)
  S <- S + diag(ridge, p) # ridge for stability
  d2 <- stats::mahalanobis(X, center = mu, cov = S)
  df <- ncol(X_HC)
  risk <- pchisq(d2, df = df)  # higher = more SCZ-like
  list(risk = as.numeric(risk), center = mu, cov = S)
}

scale01 <- function(x) { rng <- range(x, finite = TRUE); if (diff(rng) == 0) rep(0.5, length(x)) else (x - rng[1]) / diff(rng) }

# OCSVM fit/predict
fit_ocsvm <- function(X_HC, nu = 0.1, gamma = "scale") {
  if (nrow(X_HC) < 5) stop("[OCSVM] Need at least 5 NC samples to fit.", call. = FALSE)
  pre <- prep_for_ocsvm(X_HC, label = "NC-TRAIN"); XH <- pre$X; keep_idx <- pre$keep
  if (identical(gamma, "scale")) {
    vmean <- mean(apply(XH, 2, stats::var))
    gamma <- if (is.finite(vmean) && vmean > 0) 1 / (ncol(XH) * vmean) else 1 / ncol(XH)
  } else if (identical(gamma, "median")) {
    gamma <- median_gamma(XH)
  }
  if (!is.finite(gamma) || gamma <= 0) gamma <- 1 / ncol(XH)
  model <- e1071::svm(x = XH, y = NULL, type = "one-classification",
                      kernel = "radial", nu = nu, gamma = gamma, scale = FALSE)
  list(model = model, gamma = gamma, keep = keep_idx)
}
ocsvm_risk <- function(ocm, X) {
  if (is.null(ocm)) return(rep(NA_real_, nrow(X)))
  Xk <- X[, ocm$keep, drop = FALSE]; Xk[!is.finite(Xk)] <- 0
  dv <- attributes(predict(ocm$model, Xk, decision.values = TRUE))$decision.values
  dv <- as.numeric(dv)
  1 - scale01(dv)  # higher = more SCZ-like
}

# Ensure directory exists
ensure_dir <- function(p) {
  if (!dir.exists(p)) dir.create(p, recursive = TRUE, showWarnings = FALSE)
  normalizePath(p, mustWork = FALSE)
}

# Optional: GMM on NC
fit_gmm_nc <- function(X_HC, G = 1:6, modelNames = c("EEE","EEV","VEV","VVV"), warn_large_p = TRUE) {
  if (nrow(X_HC) < 20 && warn_large_p)
    message("[GMM|WARN] Very few NC samples for GMM.")
  mod <- try(mclust::Mclust(X_HC, G = G, modelNames = modelNames, verbose = FALSE), silent = TRUE)
  if (inherits(mod, "try-error") || is.null(mod)) {
    message("[GMM] Mclust failed or returned NULL.")
    return(NULL)
  }
  mod
}
gmm_nll <- function(mod, X) {
  pr <- try(predict(mod, X), silent = TRUE)
  if (inherits(pr, "try-error") || is.null(pr) || is.null(pr$density)) return(rep(NA_real_, nrow(X)))
  dens <- as.numeric(pr$density)
  dens_ok <- is.finite(dens) & dens > .Machine$double.xmin
  dens[!dens_ok] <- .Machine$double.xmin
  -log(dens)
}
gmm_risk_from_ref <- function(nll, nll_ref) {
  ref <- nll_ref[is.finite(nll_ref)]
  if (length(ref) < 5) stop("[GMM] nll_ref is empty or invalid — cannot build ECDF.", call. = FALSE)
  Fhat <- ecdf(ref); out <- Fhat(nll); out[!is.finite(nll)] <- NA_real_
  as.numeric(out)
}

# LOAD & ALIGN THE THREE BLOCKS
print_covnames <- function(blocks, tags, site_label) {
  message("[COV|SITE] ", site_label)
  for (i in seq_along(blocks)) {
    b <- blocks[[i]]; tg <- tags[[i]]
    n_cov <- if (is.null(b$CovNames)) 0 else length(b$CovNames)
    message(sprintf("  - Block %d [%s]: %d covariate names", i, tg, n_cov))
    if (n_cov > 0) {
      show <- utils::head(as.vector(b$CovNames), 12)
      message("    CovNames (head): ", paste(show, collapse=", "))
    } else {
      message("    (no Cov/CovNames present)")
    }
  }
}

message("[INFO] Reading TRAIN blocks…")
Tr_blocks <- lapply(train_mat_paths, function(p) {
  message("  - ", basename(p))
  read_block(p)
})

message("[INFO] Reading TEST  blocks…")
Te_blocks <- lapply(test_mat_paths, function(p) {
  message("  - ", basename(p))
  read_block(p)
})

print_covnames(Tr_blocks, block_tags, site_label = "TRAIN")
print_covnames(Te_blocks, block_tags, site_label = "TEST")

check_ids <- function(blocks) {
  ids <- lapply(blocks, function(x) x$id)
  all_same <- all(sapply(ids[-1], function(z) identical(z, ids[[1]])))
  if (!all_same) stop_quietly("IDs are not aligned across the three blocks for a site.")
  ids[[1]]
}
check_labels <- function(blocks) {
  ys <- lapply(blocks, function(x) x$y)
  all_same <- all(sapply(ys[-1], function(z) identical(z, ys[[1]])))
  if (!all_same) stop_quietly("Labels are not aligned across the three blocks for a site.")
  ys[[1]]
}
IDtr <- check_ids(Tr_blocks)
IDte <- check_ids(Te_blocks)
Ytrn <- check_labels(Tr_blocks)
Yten <- check_labels(Te_blocks)

# Validate labels (1=NC, 2=SCZ), allow {0,1} fallback
validate_labels <- function(y, site = "", allow_zero_one_fallback = TRUE) {
  yy <- as.numeric(y)
  uniq <- sort(unique(yy))
  if (allow_zero_one_fallback && length(uniq) <= 2 && all(uniq %in% c(0,1))) {
    message(sprintf("[LABEL|WARN] %s: detected {0,1}. Remapping to {1=NC,2=SCZ}.", site))
    yy <- ifelse(yy == 0, 1, 2); uniq <- sort(unique(yy))
  }
  if (any(!yy %in% c(1,2) | is.na(yy))) {
    stop(sprintf("[LABEL|ERR] %s: labels must be 1 (NC) or 2 (SCZ). Found unique: %s",
                 site, paste(uniq, collapse=",")), call. = FALSE)
  }
  message(sprintf("[LABEL] %s counts — NC(1): %d | SCZ(2): %d",
                  site, sum(yy==1), sum(yy==2)))
  yy
}
Ytrn <- validate_labels(Ytrn, site = "TRAIN")
Yten <- validate_labels(Yten, site = "TEST")

# Per-block covariate map
cov_map <- list(
  default = c("AGE","SEX"),
  Volume  = c("AGE","SEX","TIV")
)

# Residualize (optional) and scale each block; then optionally equalize blocks
process_block_pair <- function(TrB, TeB, tag) {
  Xtr <- TrB$X; colnames(Xtr) <- paste(tag, as.vector(TrB$names), sep = "::")
  Xte <- TeB$X; colnames(Xte) <- paste(tag, as.vector(TeB$names), sep = "::")
  if (regress_covariates) {
    want_cov  <- if (!is.null(cov_map[[tag]])) cov_map[[tag]] else cov_map$default
    CovTr_tag <- match_covariates(TrB$Cov, TrB$CovNames, want_cov, allow_partial = TRUE)
    CovTe_tag <- match_covariates(TeB$Cov, TeB$CovNames, want_cov, allow_partial = TRUE)
    if (!is.null(CovTr_tag)) Xtr <- residualize_matrix(Xtr, CovTr_tag, context_label = paste0("TRAIN:", tag))
    if (!is.null(CovTe_tag)) Xte <- residualize_matrix(Xte, CovTe_tag, context_label = paste0("TEST:", tag))
  }
  sc <- fit_scaler(Xtr)
  Xtr.z <- apply_scaler(Xtr, sc)
  Xte.z <- apply_scaler(Xte, sc)
  if (equalize_blocks) {
    v_mean <- mean(apply(Xtr.z, 2, var))
    if (is.finite(v_mean) && v_mean > 0) {
      Xtr.z <- Xtr.z / sqrt(v_mean)
      Xte.z <- Xte.z / sqrt(v_mean)
    }
  }
  list(Xtr = Xtr.z, Xte = Xte.z, scaler = sc)
}

proc_list <- mapply(process_block_pair, Tr_blocks, Te_blocks, block_tags, SIMPLIFY = FALSE)

# Concatenate blocks
Xtr_joint <- do.call(cbind, lapply(proc_list, `[[`, "Xtr"))
Xte_joint <- do.call(cbind, lapply(proc_list, `[[`, "Xte"))

# Clean pair before PCA
san <- sanitize_pair(Xtr_joint, Xte_joint)
Xtr_joint <- san$Xtr; Xte_joint <- san$Xte

# ---------------------------------------------------------------------
# PCA 
if (use_pca) {
  message("[INFO] PCA on TRAIN (joint), keeping ≥ ", round(pca_var_keep*100), "% variance")
  pr      <- fit_pca_keep(Xtr_joint, var_keep = pca_var_keep)
  Xtr.lat <- project_pca(Xtr_joint, pr)
  Xte.lat <- project_pca(Xte_joint, pr)
} else {
  pr      <- NULL
  Xtr.lat <- Xtr_joint; Xte.lat <- Xte_joint
}

# ---------------------------------------------------------------------
# NC INDEX (label==1)
idx_HC <- which(Ytrn == 1)
message("[CHECK] NC in TRAIN: ", length(idx_HC), " / ", length(Ytrn))

# Initialize risk vectors with correct lengths
n_tr <- nrow(Xtr.lat); n_te <- nrow(Xte.lat)
risk_tr_maha  <- rep(NA_real_, n_tr); risk_te_maha  <- rep(NA_real_, n_te)
risk_tr_gmm   <- rep(NA_real_, n_tr); risk_te_gmm   <- rep(NA_real_, n_te)
risk_tr_ocsvm <- rep(NA_real_, n_tr); risk_te_ocsvm <- rep(NA_real_, n_te)

# ---------------------------------------------------------------------
# (OPT) MAHALANOBIS
if (use_mahalanobis) {
  message("[INFO] Fitting NC Mahalanobis risk model on TRAIN")
  mah_tr <- mahalanobis_risk(Xtr.lat, Xtr.lat[idx_HC, , drop = FALSE])
  mah_te <- mahalanobis_risk(Xte.lat, Xtr.lat[idx_HC, , drop = FALSE])
  risk_tr_maha <- mah_tr$risk; risk_te_maha <- mah_te$risk
  message("[DBG] TRAIN NC Mahalanobis quantiles: ",
          paste(round(quantile(risk_tr_maha[Ytrn==1], probs=c(.1,.25,.5,.75,.9), na.rm=TRUE),3), collapse=", "))
} else {
  mah_tr <- list(center = NULL, cov = NULL)
  message("[INFO] Skipping Mahalanobis (use_mahalanobis=FALSE)")
}

# ---------------------------------------------------------------------
# (OPT) GMM
if (use_gmm) {
  message("[INFO] Fitting NC Gaussian Mixture (Mclust) on TRAIN")
  gmm_mod <- fit_gmm_nc(Xtr.lat[idx_HC, , drop = FALSE])
  nll_tr_nc <- if (!is.null(gmm_mod)) gmm_nll(gmm_mod, Xtr.lat[idx_HC, , drop = FALSE]) else numeric(0)
  need_fallback <- (length(nll_tr_nc) == 0) || (!any(is.finite(nll_tr_nc)))
  if (need_fallback) {
    message("[GMM|BACKUP] Using single Gaussian with ridge covariance.")
    Xref <- Xtr.lat[idx_HC, , drop = FALSE]; mu <- colMeans(Xref)
    S <- stats::cov(Xref) + diag(1e-3, ncol(Xref))
    nll_tr    <- -mvtnorm::dmvnorm(Xtr.lat, mean = mu, sigma = S, log = TRUE)
    nll_te    <- -mvtnorm::dmvnorm(Xte.lat, mean = mu, sigma = S, log = TRUE)
    risk_tr_gmm <- gmm_risk_from_ref(nll_tr, nll_tr_nc)
    risk_te_gmm <- gmm_risk_from_ref(nll_te, nll_tr_nc)
    gmm_mod <- NULL
  } else {
    nll_tr <- gmm_nll(gmm_mod, Xtr.lat)
    nll_te <- gmm_nll(gmm_mod, Xte.lat)
    if (!any(is.finite(nll_tr)) || !any(is.finite(nll_te))) {
      message("[GMM|BACKUP] Mclust densities invalid on full set — falling back to single Gaussian.")
      Xref <- Xtr.lat[idx_HC, , drop = FALSE]; mu <- colMeans(Xref)
      S <- stats::cov(Xref) + diag(1e-3, ncol(Xref))
      nll_tr    <- -mvtnorm::dmvnorm(Xtr.lat, mean = mu, sigma = S, log = TRUE)
      nll_te    <- -mvtnorm::dmvnorm(Xte.lat, mean = mu, sigma = S, log = TRUE)
      gmm_mod   <- NULL
    }
    risk_tr_gmm <- gmm_risk_from_ref(nll_tr, nll_tr_nc)
    risk_te_gmm <- gmm_risk_from_ref(nll_te, nll_tr_nc)
  }
} else {
  gmm_mod <- NULL
  message("[INFO] Skipping GMM (use_gmm=FALSE)")
}

# ---------------------------------------------------------------------
# ONE-CLASS SVM
if (use_ocsvm) {
  if (length(idx_HC) < 5) {
    message(sprintf("[OCSVM|SKIP] Only %d NC in TRAIN — skipping one-class SVM. (Need ≥ 5)", length(idx_HC)))
    ocm <- NULL
  } else {
    message("[INFO] Fitting NC One-Class SVM (radial)")
    ocm <- fit_ocsvm(Xtr.lat[idx_HC, , drop = FALSE], nu = ocsvm_nu, gamma = ocsvm_gamma)
    risk_tr_ocsvm <- ocsvm_risk(ocm, Xtr.lat)
    risk_te_ocsvm <- ocsvm_risk(ocm, Xte.lat)
  }
} else {
  ocm <- NULL
  message("[INFO] Skipping OCSVM (use_ocsvm=FALSE)")
}

# ---------------------------------------------------------------------
# THRESHOLD FUNCTIONS
youden_threshold <- function(score, y) {
  s  <- as.numeric(score); yy <- as.numeric(y)
  ok <- is.finite(s) & (yy %in% c(1,2)); s <- s[ok]; yy <- yy[ok]
  if (length(s) < 3 || length(unique(yy)) < 2) {
    warning("[Youden] Not enough valid data; falling back to 0.5 threshold.")
    return(list(threshold = 0.5, sens = NA_real_, spec = NA_real_))
  }
  resp <- as.integer(yy == 2)
  roc_obj <- try(pROC::roc(resp, s, quiet = TRUE, direction = "<"), silent = TRUE)
  if (inherits(roc_obj, "try-error")) return(list(threshold = 0.5, sens = NA_real_, spec = NA_real_))
  co <- pROC::coords(roc_obj, "best", best.method = "youden",
                     ret = c("threshold","sensitivity","specificity"), transpose = FALSE)
  get_num <- function(x, key) {
    if (is.null(x)) return(NA_real_)
    if (is.list(x) && !is.data.frame(x)) val <- x[[key]]
    else if (is.data.frame(x))           val <- x[[key]][1]
    else                                 val <- x[[key]]
    if (is.null(val) && length(x) >= 1) val <- x[1]
    as.numeric(val)
  }
  thr  <- get_num(co, "threshold")
  sens <- get_num(co, "sensitivity")
  spec <- get_num(co, "specificity")
  if (!is.finite(thr)) thr <- 0.5
  list(threshold = thr, sens = sens, spec = spec)
}
nc_quantile_threshold <- function(score, y, q = 0.95) {
  s <- as.numeric(score); yy <- as.numeric(y)
  s_nc <- s[yy == 1 & is.finite(s)]
  if (length(s_nc) < 5) {
    warning("[NC-Quantile] Too few NC to set threshold; fallback 0.5")
    return(list(threshold = 0.5, note = "fallback"))
  }
  thr <- as.numeric(stats::quantile(s_nc, probs = q, na.rm = TRUE, names = FALSE))
  list(threshold = thr, note = sprintf("NC %dth percentile", round(q*100)))
}

# ---------------------------------------------------------------------
# Learn thresholds on train

thr_maha <- thr_ocsvm <- thr_gmm <- NULL
thr_ocsvm_youden <- NULL
if (learn_thresholds) {
  message("[INFO] Learning thresholds on TRAIN via Youden J + NC-quantile (for OCSVM)")
  if (use_mahalanobis) thr_maha  <- youden_threshold(risk_tr_maha,  Ytrn)
  if (use_ocsvm) {
    thr_ocsvm_youden <- youden_threshold(risk_tr_ocsvm, Ytrn)
    thr_ocsvm        <- nc_quantile_threshold(risk_tr_ocsvm, Ytrn, q = ocsvm_nc_quantile)
    message(sprintf("[Youden|OCSVM]=%.3f  | [NC%02d]=%.3f",
                    thr_ocsvm_youden$threshold, round(ocsvm_nc_quantile*100), thr_ocsvm$threshold))
    prop_nc_above <- mean(risk_tr_ocsvm[Ytrn==1] >= thr_ocsvm$threshold, na.rm = TRUE)
    message(sprintf("[CHK] NC fraction above OCSVM threshold (TRAIN): %.3f (target≈%.3f)",
                    prop_nc_above, 1 - ocsvm_nc_quantile))
  }
  if (use_gmm)         thr_gmm   <- youden_threshold(risk_tr_gmm,   Ytrn)
}

assign_category <- function(score, thr) {
  if (is.null(thr) || all(is.na(score))) return(rep(NA_character_, length(score)))
  ifelse(score >= thr$threshold, "SCZ_like", "NC_like")
}

cat_tr_maha  <- if (use_mahalanobis) assign_category(risk_tr_maha, thr_maha) else rep(NA_character_, length(risk_tr_maha))
cat_te_maha  <- if (use_mahalanobis) assign_category(risk_te_maha, thr_maha) else rep(NA_character_, length(risk_te_maha))
cat_tr_ocsvm <- if (use_ocsvm)       assign_category(risk_tr_ocsvm, thr_ocsvm) else rep(NA_character_, length(risk_tr_ocsvm))
cat_te_ocsvm <- if (use_ocsvm)       assign_category(risk_te_ocsvm, thr_ocsvm) else rep(NA_character_, length(risk_te_ocsvm))
cat_tr_gmm   <- if (use_gmm)         assign_category(risk_tr_gmm,  thr_gmm)    else rep(NA_character_, length(risk_tr_gmm))
cat_te_gmm   <- if (use_gmm)         assign_category(risk_te_gmm,  thr_gmm)    else rep(NA_character_, length(risk_te_gmm))

if (learn_thresholds) {
  if (use_ocsvm && !is.null(thr_ocsvm_youden))
    message(sprintf("[Youden|OCSVM] thr=%.4f", thr_ocsvm_youden$threshold))
  if (use_gmm && !is.null(thr_gmm))
    message(sprintf("[Youden|GMM]   thr=%.4f", thr_gmm$threshold))
  if (use_mahalanobis && !is.null(thr_maha))
    message(sprintf("[Youden|MAHA]  thr=%.4f", thr_maha$threshold))
}

.check_same_len <- function(ids, ...) {
  lens <- vapply(list(...), length, integer(1))
  if (!all(lens == length(ids))) {
    stop(sprintf("[PACK] Length mismatch: ids=%d vs c(%s)",
                 length(ids), paste(lens, collapse=",")), call. = FALSE)
  }
}

# ---------------------------------------------------------------------
# Pack results
ensure_dir(output_dir)
n_tr <- nrow(Xtr.lat); n_te <- nrow(Xte.lat)
stopifnot(length(IDtr) == n_tr, length(IDte) == n_te)

# Before make_tbl():
.check_same_len(IDtr, risk_tr_maha, risk_tr_ocsvm, risk_tr_gmm, cat_tr_maha, cat_tr_ocsvm, cat_tr_gmm)
.check_same_len(IDte, risk_te_maha, risk_te_ocsvm, risk_te_gmm, cat_te_maha, cat_te_ocsvm, cat_te_gmm)

make_tbl <- function(ids, site, y_raw,
                     risk_maha, risk_ocsvm, risk_gmm,
                     cat_maha,  cat_ocsvm,  cat_gmm) {
  tibble(
    FeatureSet = as.character(feature_set_id),
    Site   = as.character(site),
    ID     = as.character(ids),
    Label  = ifelse(is.na(y_raw), NA_character_, ifelse(y_raw == 1, "NC", "SCZ")),
    Risk_Mahalanobis = as.numeric(risk_maha),
    Risk_OCSVM       = as.numeric(risk_ocsvm),
    Risk_GMM         = as.numeric(risk_gmm),
    Cat_Mahalanobis  = as.character(cat_maha),
    Cat_OCSVM        = as.character(cat_ocsvm),
    Cat_GMM          = as.character(cat_gmm),
    Agree_Maha  = ifelse(is.na(Label) | is.na(Cat_Mahalanobis), NA,
                         Label == ifelse(Cat_Mahalanobis=="SCZ_like","SCZ","NC")),
    Agree_OCSVM = ifelse(is.na(Label) | is.na(Cat_OCSVM), NA,
                         Label == ifelse(Cat_OCSVM=="SCZ_like","SCZ","NC")),
    Agree_GMM   = ifelse(is.na(Label) | is.na(Cat_GMM), NA,
                         Label == ifelse(Cat_GMM=="SCZ_like","SCZ","NC"))
  )
}

res_tr <- make_tbl(IDtr, "LIBD", Ytrn,
                   risk_tr_maha, risk_tr_ocsvm, risk_tr_gmm,
                   cat_tr_maha,  cat_tr_ocsvm,  cat_tr_gmm)
res_te <- make_tbl(IDte, "UNIBA1",   Yten,
                   risk_te_maha, risk_te_ocsvm, risk_te_gmm,
                   cat_te_maha,  cat_te_ocsvm,  cat_te_gmm)
res_all <- bind_rows(res_tr, res_te)

csv_out <- file.path(output_dir, paste0("RiskScores_", feature_set_id, "_UNIBA1_to_UNIBA2.csv"))
write_csv(res_all, csv_out)

# Save fitted objects for reuse/repro
rds_out <- file.path(output_dir, paste0("RiskModels_", feature_set_id, "_UNIBA2.RDS"))
saveRDS(list(
  scaler_blocks       = lapply(proc_list, `[[`, "scaler"),
  block_tags          = block_tags,
  equalize_blocks     = equalize_blocks,
  pca                 = pr,
  mahalanobis         = if (use_mahalanobis) list(center = mah_tr$center, cov = mah_tr$cov) else NULL,
  ocsvm               = ocm,
  gmm                 = if (use_gmm) gmm_mod else NULL,
  thr_maha            = thr_maha,
  thr_ocsvm           = thr_ocsvm,
  thr_ocsvm_youden    = thr_ocsvm_youden,
  thr_gmm             = thr_gmm,
  config              = list(use_pca = use_pca, pca_var_keep = pca_var_keep, cov_map = cov_map,
                             use_mahalanobis = use_mahalanobis, use_ocsvm = use_ocsvm, use_gmm = use_gmm,
                             ocsvm_nu = ocsvm_nu, ocsvm_gamma = ocsvm_gamma,
                             ocsvm_nc_quantile = ocsvm_nc_quantile)
), rds_out)

message("[DONE] Wrote per-subject scores to: ", csv_out)
message("[DONE] Saved fitted objects to: ", rds_out)

# ---------------------------------------------------------------------
# Performance (TEST) and plots

df_test <- res_all %>% filter(Site == "Test Site")

# Select which risks to evaluate
risk_cols <- c()
if (use_mahalanobis) risk_cols <- c(risk_cols, "Risk_Mahalanobis")
if (use_ocsvm)       risk_cols <- c(risk_cols, "Risk_OCSVM")
if (use_gmm)         risk_cols <- c(risk_cols, "Risk_GMM")

if (length(risk_cols) == 0) {
  message("[PERF] No active model: skipping metrics and plots.")
} else {
  # Use thresholds learned on TRAIN
  thr_map <- list()
  if (use_mahalanobis) thr_map$Risk_Mahalanobis <- if (!is.null(thr_maha))  thr_maha$threshold  else 0.5
  if (use_ocsvm)       thr_map$Risk_OCSVM       <- if (!is.null(thr_ocsvm)) thr_ocsvm$threshold else 0.5
  if (use_gmm)         thr_map$Risk_GMM         <- if (!is.null(thr_gmm))   thr_gmm$threshold   else 0.5
  
  eval_risk_performance <- function(df, score_col, thr) {
    y <- ifelse(df$Label == "SCZ", 1, 0)
    s <- df[[score_col]]
    roc_obj <- try(pROC::roc(y, s, quiet = TRUE), silent = TRUE)
    auc <- if (!inherits(roc_obj, "try-error")) as.numeric(pROC::auc(roc_obj)) else NA_real_
    pred_bin <- ifelse(s >= thr, 1, 0)
    TP <- sum(pred_bin == 1 & y == 1); TN <- sum(pred_bin == 0 & y == 0)
    FP <- sum(pred_bin == 1 & y == 0); FN <- sum(pred_bin == 0 & y == 1)
    ACC  <- (TP + TN) / (TP + TN + FP + FN)
    SENS <- ifelse(TP+FN==0, NA, TP/(TP+FN))
    SPEC <- ifelse(TN+FP==0, NA, TN/(TN+FP))
    BAC  <- mean(c(SENS, SPEC), na.rm = TRUE)
    tibble(Model = score_col,
           Metric=c("AUC","Accuracy","Sensitivity","Specificity","BalancedAccuracy"),
           Value=c(auc, ACC, SENS, SPEC, BAC))
  }
  
  metrics_list <- lapply(risk_cols, function(rc) eval_risk_performance(df_test, rc, thr_map[[rc]]))
  metrics_all  <- bind_rows(metrics_list)
  cat("\n================ Performance on TEST ================\n")
  print(metrics_all)
  
  # Plots
  df_long <- df_test %>%
    select(Label, all_of(risk_cols)) %>%
    pivot_longer(cols = all_of(risk_cols), names_to = "Model", values_to = "Risk")
  
  p_box <- ggplot(df_long, aes(x = Label, y = Risk, fill = Label)) +
    geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.5) +
    geom_jitter(width = 0.2, alpha = 0.2) +
    facet_wrap(~Model, scales = "free_y") +
    labs(title = "Risk distributions (Test set)",
         y = "Risk score", x = "Diagnosis") +
    theme_minimal(base_size = 13) +
    theme(legend.position = "none")
  
  p_violin <- ggplot(df_long, aes(x = Label, y = Risk, fill = Label)) +
    geom_violin(trim = FALSE, alpha = 0.7) +
    geom_boxplot(width = 0.1, color = "black", alpha = 0.4, outlier.shape = NA) +
    facet_wrap(~Model, scales = "free_y") +
    labs(title = "Risk distributions (Test set)",
         y = "Risk score", x = "Diagnosis") +
    theme_minimal(base_size = 13) +
    theme(legend.position = "none")
  
  print(p_box); print(p_violin)
  
  plot_dir <- file.path(output_dir, "plots"); dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)
  ggsave(file.path(plot_dir, paste0("Boxplot_Risks_", feature_set_id, "_TEST.png")),  p_box, width=10, height=5, dpi=300)
  ggsave(file.path(plot_dir, paste0("Violin_Risks_",  feature_set_id, "_TEST.png")), p_violin, width=10, height=5, dpi=300)
  message("[PLOTS] Saved plots to: ", plot_dir)
}

# ---------------------------------------------------------------------
# GROUP TESTS ON TEST — BOOTSTRAP

if (length(risk_cols) > 0) {
  set.seed(42)
  boot_iters      <- 500
  prop_pz         <- 0.70  # 70% SCZ
  prop_nc         <- 0.70  # 70% NC
  alpha_sig       <- 0.05
  
  # helper: select indices with replacement
  .sel_boot_idx <- function(ix, prop = 0.7) {
    n <- length(ix)
    if (n == 0) return(integer(0))
    k <- max(2L, floor(prop * n))
    sample(ix, size = k, replace = TRUE)
  }
  
  boot_out_dir <- file.path(output_dir, "bootstrap_pvals")
  dir.create(boot_out_dir, showWarnings = FALSE, recursive = TRUE)
  
  run_bootstrap_for_model <- function(df, score_col) {
    stopifnot(score_col %in% names(df))
    s <- df[[score_col]]
    y <- df$Label
    ix_nc  <- which(y == "NC"  & is.finite(s))
    ix_scz <- which(y == "SCZ" & is.finite(s))
    
    if (length(ix_nc) < 5 || length(ix_scz) < 5) {
      warning(sprintf("[BOOT] Too few subjects for %s (NC=%d, SCZ=%d).",
                      score_col, length(ix_nc), length(ix_scz)))
      return(NULL)
    }
    
    # full-sample p-value
    p_full <- tryCatch({
      wilcox.test(s[ix_scz], s[ix_nc], alternative = "two.sided")$p.value
    }, error = function(e) NA_real_)
    
    # expected subsample sizes (solo per reporting)
    k_nc  <- max(2L, floor(prop_nc * length(ix_nc)))
    k_scz <- max(2L, floor(prop_pz * length(ix_scz)))
    
    # bootstrap
    p_boot <- numeric(boot_iters)
    for (b in seq_len(boot_iters)) {
      i_nc  <- .sel_boot_idx(ix_nc,  prop = prop_nc)
      i_scz <- .sel_boot_idx(ix_scz, prop = prop_pz)
      if (length(i_nc) < 3 || length(i_scz) < 3) { p_boot[b] <- NA_real_; next }
      p_boot[b] <- suppressWarnings(
        wilcox.test(s[i_scz], s[i_nc], alternative = "two.sided")$p.value
      )
    }
    p_boot <- p_boot[is.finite(p_boot)]
    
    # metrics
    p_empirical <- mean(p_boot <= p_full, na.rm = TRUE)              # Pr(p_boot ≤ p_full)
    robustness  <- mean(p_boot <  alpha_sig, na.rm = TRUE)           # % resamples with p<alpha
    
    summary_tbl <- tibble(
      Model            = score_col,
      N_full_NC        = length(ix_nc),
      N_full_SCZ       = length(ix_scz),
      Subsample_NC_pct = paste0(round(prop_nc*100), "%"),
      Subsample_SCZ_pct= paste0(round(prop_pz*100), "%"),
      Subsample_NC_n   = k_nc,
      Subsample_SCZ_n  = k_scz,
      p_full           = round(as.numeric(p_full), 4),
      p_empirical      = round(as.numeric(p_empirical), 4),
      robust_sig_pct   = round(100*as.numeric(robustness), 1)
    )
    
    # save raw p_boot 
    csv_pvals <- file.path(boot_out_dir, paste0("boot_pvals_", score_col, ".csv"))
    readr::write_csv(tibble(p_boot = p_boot), csv_pvals)
    
    # plots
    theme_nice <- function(base_size = 13) {
      theme_minimal(base_size = base_size) +
        theme(
          panel.grid.minor = element_blank(),
          panel.grid.major.x = element_line(linewidth = 0.3, colour = "grey85"),
          panel.grid.major.y = element_line(linewidth = 0.3, colour = "grey90"),
          plot.title = element_text(face = "bold"),
          plot.subtitle = element_text(colour = "grey30"),
          axis.title = element_text(face = "bold")
        )
    }
    
    # ECDF
    png_ecdf <- file.path(boot_out_dir, paste0("boot_pvals_ecdf_", score_col, ".png"))
    g_ecdf <- ggplot(tibble(p_boot = p_boot), aes(x = p_boot)) +
      stat_ecdf(linewidth = 1) +
      geom_vline(xintercept = p_full, linetype = 2, linewidth = 0.8, colour = "#D81B60") +
      geom_vline(xintercept = alpha_sig, linetype = 3, linewidth = 0.8, colour = "#1B9E77") +
      annotate("label", x = p_full, y = 0.02, hjust = 0, size = 3.5,
               label = sprintf("p_full = %.4g\np_empirical = %.3f", p_full, p_empirical),
               fill = "white", colour = "#D81B60", label.size = 0.2) +
      labs(title = paste0("ECDF bootstrap p-values — ", score_col),
           subtitle = "Red line: p_full • Green line: α",
           x = "p (bootstrap)", y = "F(p)") +
      theme_nice()
    ggsave(png_ecdf, g_ecdf, width = 8, height = 5, dpi = 300)
    
    # Histogram raw p
    dfp <- tibble(p_boot = p_boot)
    png_hist <- file.path(boot_out_dir, paste0("boot_pvals_hist_", score_col, ".png"))
    g_hist <- ggplot(dfp, aes(x = p_boot)) +
      geom_histogram(bins = 40, fill = "grey75", colour = "grey55") +
      geom_density(linewidth = 0.8, alpha = 0.25, fill = "#1f78b4") +
      geom_vline(xintercept = p_full, linetype = 2, linewidth = 0.8, colour = "#D81B60") +
      geom_vline(xintercept = alpha_sig, linetype = 3, linewidth = 0.8, colour = "#1B9E77") +
      labs(title = paste0("Bootstrap p-values distribution — ", score_col),
           subtitle = sprintf("%% sig (p<%.02f) = %.1f%%", alpha_sig, 100*robustness),
           x = "p (bootstrap)", y = "Density") +
      theme_nice()
    ggsave(png_hist, g_hist, width = 8, height = 5, dpi = 300)
    
    # Histogram zoom (0..95° percentile)
    p95 <- as.numeric(quantile(p_boot, 0.95, na.rm = TRUE))
    png_hist_zoom <- file.path(boot_out_dir, paste0("boot_pvals_hist_zoom_", score_col, ".png"))
    g_hist_zoom <- g_hist + coord_cartesian(xlim = c(0, p95))
    ggsave(png_hist_zoom, g_hist_zoom, width = 8, height = 5, dpi = 300)
    
    # -log10(p)
    to_pos <- function(x) { x[!is.finite(x) | x <= 0] <- .Machine$double.xmin; x }
    dfp$mlog10 <- -log10(to_pos(dfp$p_boot))
    mlog10_pfull <- -log10(to_pos(p_full))
    mlog10_alpha <- -log10(alpha_sig)
    png_mlog10 <- file.path(boot_out_dir, paste0("boot_pvals_mlog10_", score_col, ".png"))
    g_log <- ggplot(dfp, aes(x = mlog10)) +
      geom_histogram(bins = 40, fill = "grey75", colour = "grey55") +
      geom_density(linewidth = 0.8, alpha = 0.25, fill = "#33a02c") +
      geom_vline(xintercept = mlog10_pfull, linetype = 2, linewidth = 0.8, colour = "#D81B60") +
      geom_vline(xintercept = mlog10_alpha, linetype = 3, linewidth = 0.8, colour = "#1B9E77") +
      annotate("label", x = mlog10_pfull, y = Inf, vjust = 1.2, size = 3.5,
               label = sprintf("p_full = %.4g\np_emp = %.3f", p_full, p_empirical),
               fill = "white", colour = "#D81B60", label.size = 0.2) +
      labs(title = paste0("Distribution −log10(p) — ", score_col),
           subtitle = "Red line: −log10(p_full) • Green line: −log10(α)",
           x = expression(-log[10](p)), y = "Density") +
      theme_nice()
    ggsave(png_mlog10, g_log, width = 8, height = 5, dpi = 300)
    
    message(sprintf("[BOOT|%s] p_full=%.4f | p_empirical=%.4f | %%sig=%.1f%% | nboot=%d",
                    score_col, round(p_full,4), round(p_empirical,4), 100*robustness, length(p_boot)))
    
    list(
      summary = summary_tbl,
      p_boot  = p_boot,
      files   = list(
        csv       = csv_pvals,
        ecdf      = png_ecdf,
        hist      = png_hist,
        hist_zoom = png_hist_zoom,
        mlog10    = png_mlog10
      )
    )
  }
  
  
  boot_summaries <- lapply(risk_cols, function(rc) run_bootstrap_for_model(df_test, rc))
  boot_summaries <- boot_summaries[!vapply(boot_summaries, is.null, logical(1))]
  
  if (length(boot_summaries)) {
    summary_all <- dplyr::bind_rows(lapply(boot_summaries, `[[`, "summary"))
    readr::write_csv(summary_all, file.path(boot_out_dir, "bootstrap_summary.csv"))
    print(summary_all)
    message("[BOOT] Files saved to: ", boot_out_dir)
  } else {
    message("[BOOT] No valid model for bootstrap.")
  }
}

plot_boot_pvals <- function(p_boot, alpha = 0.05, model = "Risk_OCSVM", save = NULL) {
  df <- tibble(p_boot = p_boot[is.finite(p_boot)])
  frac_sig <- mean(df$p_boot < alpha)
  
  g <- ggplot(df, aes(x = p_boot)) +
    geom_histogram(aes(y = after_stat(density)), bins = 35,
                   fill = "grey70", colour = "white") +
    geom_density(linewidth = 1, colour = "black", alpha = 0.25) +
    geom_vline(xintercept = alpha, colour = "#D81B60",
               linewidth = 1, linetype = "dashed") +
    annotate("text", x = alpha + 0.03, y = Inf, vjust = 1.5, hjust = 0,
             label = sprintf("α = %.2f", alpha),
             colour = "#D81B60", size = 4, fontface = "bold") +
    labs(title = paste0(model, " — Bootstrap p-values"),
         subtitle = sprintf("Fraction with p < %.2f: %.1f%%", alpha, 100 * frac_sig),
         x = "p-value", y = "Density") +
    theme_bw(base_size = 14) +
    theme(
      panel.grid = element_blank(),
      panel.border = element_blank(),
      axis.line = element_line(colour = "black", linewidth = 0.6),
      plot.title = element_text(face = "bold", size = 15),
      plot.subtitle = element_text(colour = "grey30", size = 12),
      axis.title = element_text(face = "bold", size = 13)
    )
  
  if (!is.null(save)) ggsave(save, g, width = 7, height = 4.5, dpi = 300, bg = "white")
  g
}

g <- plot_boot_pvals(boot_summaries[[1]]$p_boot,
                     model = boot_summaries[[1]]$summary$Model[1],
                     save  = file.path(boot_out_dir, "pvals_hist_Risk_OCSVM.png"))
print(g)
#
# Script by Fulvia Campo - LOSO-CV Random Forest + ROI permutation importance
# 

# Config
datasets <- list(
  COHORT1 = file.path("/link/to/your/workspace", "Cohort1_Degree.mat"),
  COHORT2   = file.path("/link/to/your/workspace", "Cohort2A_Degree.mat"),
  COHORT3 = file.path("/link/to/your/workspace", "Cohort3_Degree.mat")
)
output_base_dir <- "/link/to/your/output/folder"
dir.create(output_base_dir, recursive = TRUE, showWarnings = FALSE)

# Libraries
library(R.matlab)
suppressPackageStartupMessages({
  have_ranger <- requireNamespace("ranger", quietly = TRUE)
  if (!have_ranger) library(randomForest)
  library(caret)
  library(pROC)
})

# Utilities
dbg <- function(...) cat(sprintf("[DEBUG %s] ", format(Sys.time(), "%H:%M:%S")), sprintf(...), "\n")

safe_confusion <- function(pred, truth, positive) {
  pred  <- as.character(pred); truth <- as.character(truth); positive <- as.character(positive)
  lv_all <- sort(unique(c(truth, pred, positive)))
  if (length(lv_all)<2) lv_all <- c(setdiff(c("1","2"), positive)[1], positive)
  if (length(lv_all)>2) lv_all <- c(positive, setdiff(lv_all, positive)[1])
  negative <- setdiff(lv_all, positive)[1]
  pred_f  <- factor(pred,  levels=c(negative, positive))
  truth_f <- factor(truth, levels=c(negative, positive))
  TN <- sum(pred_f==negative & truth_f==negative, na.rm=TRUE)
  FP <- sum(pred_f==positive & truth_f==negative, na.rm=TRUE)
  FN <- sum(pred_f==negative & truth_f==positive, na.rm=TRUE)
  TP <- sum(pred_f==positive & truth_f==positive, na.rm=TRUE)
  n <- TN+FP+FN+TP
  acc  <- (TP+TN)/max(1,n); sens <- TP/max(1,TP+FN); spec <- TN/max(1,TN+FP)
  prec <- TP/max(1,TP+FP); f1 <- if ((prec+sens)>0) 2*prec*sens/(prec+sens) else NA_real_
  bacc <- mean(c(sens,spec), na.rm=TRUE)
  list(counts=c(TN=TN,FP=FP,FN=FN,TP=TP),
       metrics=c(Accuracy=acc,Sensitivity=sens,Specificity=spec,
                 BalancedAccuracy=bacc,Precision=prec,F1=f1))
}

is_single_class_pred <- function(pred_factor) {
  lv <- na.omit(as.character(pred_factor)); length(unique(lv)) <= 1
}

apply_threshold_with_fallbacks <- function(tr_scores_eval, best_cut, te_scores, dir_tr, pos_label, neg_label, dbg_prefix="[INFO]") {
  pred_te_bool <- if (identical(dir_tr,"<")) te_scores <= best_cut else te_scores >= best_cut
  te_pred <- factor(ifelse(pred_te_bool, pos_label, neg_label), levels = c(neg_label, pos_label))
  if (!is_single_class_pred(te_pred)) return(list(pred=te_pred, cutoff=best_cut, mode=sprintf("primary(train_cut=%.3f)", best_cut)))
  message("[WARN] Test predictions are single-class with primary cutoff. Trying percentile alignment...")
  q <- if (identical(dir_tr,"<")) mean(tr_scores_eval <= best_cut) else mean(tr_scores_eval >= best_cut)
  q <- min(max(q, 0.01), 0.99)
  thr_te <- as.numeric(stats::quantile(te_scores, probs=q, na.rm=TRUE, names=FALSE))
  pred_te_bool <- if (identical(dir_tr,"<")) te_scores <= thr_te else te_scores >= thr_te
  te_pred2 <- factor(ifelse(pred_te_bool, pos_label, neg_label), levels = c(neg_label, pos_label))
  if (!is_single_class_pred(te_pred2)) {
    message(sprintf("%s Percentile-align: q=%.3f -> test_cut=%.3f", dbg_prefix, q, thr_te))
    return(list(pred=te_pred2, cutoff=thr_te, mode=sprintf("percentile_align(q=%.3f)", q)))
  }
  thr_med <- as.numeric(stats::median(te_scores, na.rm=TRUE))
  pred_te_bool <- if (identical(dir_tr,"<")) te_scores <= thr_med else te_scores >= thr_med
  te_pred3 <- factor(ifelse(pred_te_bool, pos_label, neg_label), levels = c(neg_label, pos_label))
  message(sprintf("%s Using test median as cutoff: %.3f", dbg_prefix, thr_med))
  list(pred=te_pred3, cutoff=thr_med, mode="test_median")
}

permutation_auc_test <- function(true_labels, predicted_scores, n_permutations = 1000, seed = 42) {
  set.seed(seed)
  y <- factor(as.character(true_labels))
  valid <- !is.na(predicted_scores) & !is.na(y)
  y <- droplevels(y[valid]); s <- predicted_scores[valid]
  if (length(levels(y))<2 || length(s)<2) return(list(p=NA, auc=NA, plot=NULL))
  auc_null <- numeric(n_permutations)
  for (i in 1:n_permutations) {
    roc_perm <- tryCatch(pROC::roc(sample(y), s, direction="auto", quiet=TRUE), error=function(e) NA)
    auc_null[i] <- if (inherits(roc_perm,"roc")) as.numeric(pROC::auc(roc_perm)) else NA
  }
  auc_null <- na.omit(auc_null); if (!length(auc_null)) return(list(p=NA, auc=NA, plot=NULL))
  roc_obs <- pROC::roc(y, s, direction="auto", quiet=TRUE)
  auc_obs <- as.numeric(pROC::auc(roc_obs))
  p_val <- (sum(auc_null >= auc_obs) + 1) / (length(auc_null) + 1)
  list(p=p_val, auc=auc_obs, plot=NULL)
}

get_pos_scores <- function(pred, pos_level) {
  if (is.null(dim(pred))) return(as.numeric(pred))
  cols <- colnames(pred)
  if (!is.null(cols) && (pos_level %in% cols)) return(as.numeric(pred[, pos_level]))
  as.numeric(pred[, ncol(pred)])
}

# ------------------------------------------------------
# Runner
run_loso_cv <- function(
    datasets, output_base_dir,
    permute_train_auc = TRUE, n_perm = 1000, perm_seed = 42,
    residualize_covars = c("AGE","SEX"),
    include_TIV_as_feature = TRUE,
    use_robust_scaling = FALSE,
    compute_roi_importance = TRUE,
    n_perm_importance = 10
) {
  set.seed(123)
  
  # ---------- cutoff ----------
  choose_cutoff <- function(roc_obj, scores, y,
                            strategy = c("youden","closest.topleft","max_balacc","target_sens"),
                            target_sens = 0.60) {
    strategy <- match.arg(strategy)
    pick_scalar <- function(method) {
      co <- tryCatch(coords(roc_obj, "best", ret="threshold", best.method=method),
                     error=function(e) NA_real_)
      co <- as.numeric(co); if (length(co)==0 || all(!is.finite(co))) 0.5 else co[1]
    }
    if (strategy == "youden")          return(pick_scalar("youden"))
    if (strategy == "closest.topleft") return(pick_scalar("closest.topleft"))
    if (strategy == "max_balacc") {
      co <- coords(roc_obj, ret=c("threshold","sensitivity","specificity"), transpose=FALSE)
      thr <- as.numeric(co[,"threshold"]); sen <- as.numeric(co[,"sensitivity"]); spe <- as.numeric(co[,"specificity"])
      return(thr[ which.max((sen + spe)/2) ])
    }
    if (strategy == "target_sens") {
      co <- tryCatch(coords(roc_obj, ret=c("threshold","sensitivity","specificity"), transpose=FALSE),
                     error=function(e) NULL)
      if (!is.null(co)) {
        thr <- as.numeric(co[,"threshold"]); sen <- as.numeric(co[,"sensitivity"]); spe <- as.numeric(co[,"specificity"])
        ok  <- which(sen >= target_sens)
        if (length(ok) > 0) {
          cand <- ok[ which.max( (sen[ok] + spe[ok]) / 2 ) ]
          if (is.finite(thr[cand])) return(thr[cand])
        }
      }
      return(pick_scalar("youden"))
    }
  }
  
  # Scaling/residuals
  scale_with_stats <- function(M, robust=FALSE, stats=NULL) {
    if (!ncol(M)) return(list(Z=M, center=numeric(0), scale=numeric(0)))
    if (is.null(stats)) {
      if (robust) {
        center <- apply(M, 2, median, na.rm=TRUE)
        scale  <- apply(M, 2, IQR,    na.rm=TRUE)
        sd0    <- apply(M, 2, sd,     na.rm=TRUE)
        scale[!is.finite(scale) | scale==0] <- sd0[!is.finite(scale) | scale==0]
        scale[!is.finite(scale) | scale==0] <- 1
      } else {
        center <- apply(M, 2, mean, na.rm=TRUE)
        scale  <- apply(M, 2, sd,   na.rm=TRUE)
        scale[!is.finite(scale) | scale==0] <- 1
      }
    } else {
      center <- stats$center; scale <- stats$scale
    }
    Z <- sweep(M, 2, center, "-"); Z <- sweep(Z, 2, scale, "/"); Z[!is.finite(Z)] <- 0
    list(Z=Z, center=center, scale=scale)
  }
  
  residualize_features <- function(X_tr, X_te, cov_tr, cov_te, covar_names) {
    if (!ncol(X_tr) || length(covar_names)==0) return(list(X_tr=X_tr, X_te=X_te))
    fml <- as.formula(paste("~", paste(covar_names, collapse="+")))
    if ("SEX" %in% names(cov_tr)) cov_tr$SEX <- factor(cov_tr$SEX)
    if ("SEX" %in% names(cov_te)) cov_te$SEX <- factor(cov_te$SEX, levels=levels(cov_tr$SEX))
    M_tr <- model.matrix(fml, data=cov_tr)
    M_te <- model.matrix(fml, data=cov_te)
    miss_te <- setdiff(colnames(M_tr), colnames(M_te))
    if (length(miss_te)) for (cc in miss_te) M_te <- cbind(M_te, setNames(list(rep(0, nrow(M_te))), cc))
    M_te <- M_te[, colnames(M_tr), drop=FALSE]
    Xtr_res <- X_tr; Xte_res <- X_te
    for (j in seq_len(ncol(X_tr))) {
      y_tr <- X_tr[, j]
      fit  <- lm.fit(M_tr, y_tr)
      b    <- fit$coefficients
      Xtr_res[, j] <- as.numeric(y_tr - M_tr %*% b)
      y_te <- X_te[, j]
      Xte_res[, j] <- as.numeric(y_te - M_te %*% b)
    }
    list(X_tr=Xtr_res, X_te=Xte_res)
  }
  
  # ROI importance helpers
  safe_auc_core <- function(y, prob) {
    roc_obj <- tryCatch(pROC::roc(factor(as.character(y)), prob, direction="auto", quiet=TRUE),
                        error=function(e) NULL)
    if (is.null(roc_obj)) return(NA_real_)
    as.numeric(pROC::auc(roc_obj))
  }
  
  binary_metrics_core <- function(y, prob, thr) {
    y <- factor(as.character(y)); labs <- sort(levels(y))
    if (length(labs)<2) return(c(Acc=NA,Sens=NA,Spec=NA,BAC=NA))
    pos <- labs[2]
    pred <- factor(ifelse(prob >= thr, pos, labs[1]), levels=labs)
    TN <- sum(pred==labs[1] & y==labs[1]); FP <- sum(pred==pos & y==labs[1])
    FN <- sum(pred==labs[1] & y==pos);     TP <- sum(pred==pos & y==pos)
    acc <- (TP+TN)/max(1, TN+FP+FN+TP)
    sens <- TP/max(1, TP+FN); spec <- TN/max(1, TN+FP)
    bac <- mean(c(sens,spec))
    c(Acc=acc,Sens=sens,Spec=spec,BAC=bac)
  }
  
  .apply_train_transform <- function(X_raw, center, scale, pca_obj=NULL, n_comp_keep=NULL, pca_input_colnames=NULL) {
    X_raw <- as.data.frame(X_raw, check.names = FALSE)
    cn <- colnames(X_raw)
    cvec <- center[cn]; svec <- scale[cn]
    cvec[!is.finite(cvec)] <- 0
    svec[!is.finite(svec) | svec==0] <- 1
    Z <- sweep(as.matrix(X_raw), 2, cvec, "-")
    Z <- sweep(Z, 2, svec, "/")
    Z[!is.finite(Z)] <- 0
    Z <- as.data.frame(Z, check.names = FALSE)
    colnames(Z) <- cn
    if (is.null(pca_obj)) return(Z)
    miss <- setdiff(pca_input_colnames, colnames(Z))
    if (length(miss)) for (mm in miss) Z[[mm]] <- 0
    Z <- Z[, pca_input_colnames, drop=FALSE]
    proj <- as.data.frame(predict(pca_obj, Z), check.names = FALSE)
    if (!is.null(n_comp_keep)) proj <- proj[, 1:n_comp_keep, drop=FALSE]
    proj
  }
  
  .predict_scores <- function(fit, X_df, pos_label) {
    if (inherits(fit, "ranger")) {
      P <- predict(fit, data = X_df)$predictions
      cols <- colnames(P)
      if (!is.null(cols) && pos_label %in% cols) as.numeric(P[,pos_label]) else as.numeric(P[,ncol(P)])
    } else if (inherits(fit, "randomForest")) {
      as.numeric(predict(fit, X_df, type="prob")[, pos_label])
    } else stop("Model not recognized.")
  }
  
  perm_importance_on_test <- function(
    X_te_raw_roi, y_te,
    center_roi, scale_roi,
    pca_obj, n_comp_keep,
    fit_final, pos_label,
    base_scores, tr_scores_eval, best_cut,
    n_reps = 10,
    roi_name_map = NULL,
    train_feature_names = NULL,
    include_TIV = FALSE,
    tiv_te_raw = NULL, tiv_center = NULL, tiv_scale = NULL,
    tiv_in_design = FALSE,
    pca_input_colnames = NULL,
    center_all_prePCA = NULL,
    scale_all_prePCA  = NULL
  ) {
    stopifnot(nrow(X_te_raw_roi) == length(y_te))
    if (is.null(train_feature_names)) stop("train_feature_names missing")
    
    q_align <- ecdf(tr_scores_eval)(best_cut); q_align <- min(max(q_align, 0.01), 0.99)
    thr_base <- as.numeric(quantile(base_scores, probs=q_align, na.rm=TRUE, type=8))
    base_auc <- safe_auc_core(y_te, base_scores)
    base_met <- binary_metrics_core(y_te, base_scores, thr_base)
    
    roi_orig_names <- colnames(X_te_raw_roi)
    
    out <- lapply(seq_along(roi_orig_names), function(j) {
      deltas_auc <- numeric(n_reps); deltas_bac <- numeric(n_reps)
      for (r in seq_len(n_reps)) {
        Xp_raw_roi <- X_te_raw_roi
        Xp_raw_roi[, j] <- sample(Xp_raw_roi[, j])
        
        if (!is.null(pca_obj)) {
          Xp_safe <- as.data.frame(Xp_raw_roi, check.names = FALSE)
          colnames(Xp_safe) <- unname(roi_name_map[colnames(Xp_safe)])
          if (isTRUE(include_TIV) && ("TIV_feat" %in% pca_input_colnames)) {
            tiv_z_vec <- (tiv_te_raw - tiv_center) / ifelse(is.finite(tiv_scale) && tiv_scale!=0, tiv_scale, 1)
            Xp_safe$TIV_feat <- as.numeric(tiv_z_vec)
          }
          Zp <- .apply_train_transform(
            X_raw              = as.matrix(Xp_safe),
            center             = center_all_prePCA,
            scale              = scale_all_prePCA,
            pca_obj            = pca_obj,
            n_comp_keep        = n_comp_keep,
            pca_input_colnames = pca_input_colnames
          )
        } else {
          Zp <- .apply_train_transform(
            X_raw   = as.matrix(Xp_raw_roi),
            center  = center_roi,
            scale   = scale_roi,
            pca_obj = NULL
          )
          if (!is.null(roi_name_map)) colnames(Zp) <- unname(roi_name_map[colnames(Zp)])
          if (isTRUE(tiv_in_design)) {
            tiv_z <- (tiv_te_raw - tiv_center) / ifelse(is.finite(tiv_scale) && tiv_scale!=0, tiv_scale, 1)
            Zp$TIV_feat <- as.numeric(tiv_z)
          }
        }
        
        miss <- setdiff(train_feature_names, colnames(Zp))
        if (length(miss)) for (mm in miss) Zp[[mm]] <- 0
        Zp <- Zp[, train_feature_names, drop=FALSE]
        
        scr_p <- .predict_scores(fit_final, Zp, pos_label)
        thr_p <- as.numeric(quantile(scr_p, probs=q_align, na.rm=TRUE, type=8))
        auc_p <- safe_auc_core(y_te, scr_p)
        met_p <- binary_metrics_core(y_te, scr_p, thr_p)
        deltas_auc[r] <- base_auc - auc_p
        deltas_bac[r] <- base_met["BAC"] - met_p["BAC"]
      }
      c(ROI = roi_orig_names[j],
        dAUC = mean(deltas_auc, na.rm=TRUE),
        dBAC = mean(deltas_bac, na.rm=TRUE))
    })
    
    imp <- as.data.frame(do.call(rbind, out), stringsAsFactors = FALSE)
    imp$dAUC <- as.numeric(imp$dAUC); imp$dBAC <- as.numeric(imp$dBAC)
    imp[order(imp$dAUC, decreasing = TRUE), ]
  }
  
  # Hyperparams
  grid_n_pca    <- c(0, 10, 20)
  grid_ntree    <- c(500)
  grid_nodesize <- c(20, 30, 40)
  grid_maxnodes <- c(NA, 40)
  balance_grid  <- c(FALSE, TRUE)
  k_inner       <- 5
  cutoff_strategy <- "target_sens"
  target_sens     <- 0.60
  
  # Load data
  all_data_list <- list()
  for (site in names(datasets)) {
    dbg("Read MAT of %s from %s", site, datasets[[site]])
    mat <- R.matlab::readMat(datasets[[site]])
    df <- data.frame(mat$Cog, check.names=FALSE)
    colnames(df) <- as.character(unlist(mat$CogNames))
    df$AGE <- suppressWarnings(as.numeric(mat$Cov[, 1]))
    df$SEX <- suppressWarnings(as.numeric(mat$Cov[, 2]))
    if (!is.null(dim(mat$Cov)) && ncol(mat$Cov) >= 3) df$TIV <- suppressWarnings(as.numeric(mat$Cov[, 3]))
    df$ID    <- as.character(unlist(mat$ID))
    df$label <- as.factor(as.character(unlist(mat$LABEL)))
    df$Site  <- site
    all_data_list[[site]] <- df
  }
  full_data <- do.call(rbind, all_data_list)
  full_data$label <- factor(as.character(full_data$label),
                            levels = sort(unique(as.character(full_data$label))))
  dbg("FULL: n=%d, p=%d", nrow(full_data), ncol(full_data))
  
  results <- list(); auc_vec <- c()
  
  # ------------------------------------------------------
  # LOSO loop ----------------
  for (test_site in names(datasets)) {
    cat("\n================================================\n")
    cat(sprintf("LOSO-CV: Training on all sites EXCEPT %s\n", test_site))
    cat(sprintf("LOSO-CV: Testing on site %s\n", test_site))
    cat("================================================\n")
    
    train_data <- full_data[full_data$Site != test_site, , drop=FALSE]
    test_data  <- full_data[full_data$Site == test_site, , drop=FALSE]
    
    n0 <- nrow(train_data)
    train_data <- train_data[!is.na(train_data$AGE) & !is.na(train_data$SEX), , drop=FALSE]
    if (nrow(train_data) < n0) cat(sprintf("Removed %d training rows with NA in AGE/SEX. New nrow: %d\n", n0 - nrow(train_data), nrow(train_data)))
    
    if ("TIV" %in% names(train_data)) {
      imp_site <- function(x, site) {
        for (s in unique(site)) {
          idx <- which(site==s)
          med <- suppressWarnings(median(x[idx], na.rm=TRUE)); if (!is.finite(med)) med <- 0
          x[idx][is.na(x[idx])] <- med
        }
        x
      }
      train_data$TIV <- imp_site(train_data$TIV, train_data$Site)
      test_data$TIV  <- imp_site(test_data$TIV,  test_data$Site)
      dbg("Site-wise imputed TIV: TRAIN NA=%d, TEST NA=%d",
          sum(is.na(train_data$TIV)), sum(is.na(test_data$TIV)))
    }
    
    # Feature set
    covar_all <- c("AGE","SEX","TIV","ID","label","Site")
    feats <- setdiff(names(train_data), intersect(covar_all, names(train_data)))
    okCols_tr <- if (length(feats)) colMeans(!is.na(train_data[feats])) > 0.4 else logical(0)
    feats <- feats[okCols_tr]
    
    take_cols_tr <- c(intersect(c("AGE","SEX","TIV","ID","label","Site"), names(train_data)), feats)
    take_cols_te <- c(intersect(c("AGE","SEX","TIV","ID","label","Site"), names(test_data)),  feats)
    train_data <- train_data[, take_cols_tr, drop=FALSE]
    test_data  <- test_data[,  take_cols_te, drop=FALSE]
    
    okRows_tr <- if (length(feats)) rowMeans(!is.na(train_data[feats])) > 0.8 else rep(TRUE, nrow(train_data))
    okRows_te <- if (length(feats)) rowMeans(!is.na(test_data[feats]))  > 0.8 else rep(TRUE, nrow(test_data))
    train_data <- train_data[okRows_tr, , drop=FALSE]
    test_data  <- test_data[ okRows_te,  , drop=FALSE]
    
    dbg("After filtering: TRAIN n=%d, TEST n=%d, #feats=%d", nrow(train_data), nrow(test_data), length(feats))
    if (length(unique(train_data$label)) < 2) { cat(sprintf("Skip: training (no %s) single class.\n", test_site)); next }
    
    impute_by_site <- function(X, sites) {
      if (!ncol(X)) return(X)
      X2 <- X
      for (s in unique(sites)) {
        idx <- which(sites==s)
        for (j in seq_len(ncol(X2))) {
          v <- X2[idx,j]; med <- suppressWarnings(median(v, na.rm=TRUE)); if (!is.finite(med)) med <- 0
          v[is.na(v)] <- med; X2[idx,j] <- v
        }
      }
      X2
    }
    X_tr_df <- as.data.frame(train_data[feats], check.names=FALSE)
    X_te_df <- as.data.frame(test_data[feats],  check.names=FALSE)
    X_tr_df <- impute_by_site(X_tr_df, train_data$Site)
    X_te_df <- impute_by_site(X_te_df, test_data$Site)
    
    # Residualization (optional)
    resid_cov <- intersect(residualize_covars, intersect(c("AGE","SEX","TIV"), names(train_data)))
    if (length(resid_cov)) {
      cov_tr <- train_data[, resid_cov, drop=FALSE]
      cov_te <- test_data[,  resid_cov, drop=FALSE]
      rr <- residualize_features(as.matrix(X_tr_df), as.matrix(X_te_df), cov_tr, cov_te, resid_cov)
      X_tr_df <- as.data.frame(rr$X_tr); X_te_df <- as.data.frame(rr$X_te)
      dbg("Train-only residualization applied (covariates: %s).", paste(resid_cov, collapse=","))
    }
    
    # Scaling TRAIN
    sc_tr <- scale_with_stats(as.matrix(X_tr_df), robust = use_robust_scaling, stats = NULL)
    X_tr_scaled <- sc_tr$Z
    sc_te <- scale_with_stats(as.matrix(X_te_df), robust = use_robust_scaling,
                              stats = list(center=sc_tr$center, scale=sc_tr$scale))
    X_te_scaled <- sc_te$Z
    dbg("Scaling %s.", if (use_robust_scaling) "robust (median/IQR)" else "z-score (mean/SD)")
    
    # TIV as a feature
    sc_tiv <- NULL
    if (isTRUE(include_TIV_as_feature) && ("TIV" %in% names(train_data))) {
      tiv_tr <- matrix(train_data$TIV, ncol=1)
      tiv_te <- matrix(test_data$TIV,  ncol=1)
      sc_tiv <- scale_with_stats(tiv_tr, robust = use_robust_scaling, stats = NULL)
      tiv_tr_z <- sc_tiv$Z
      tiv_te_z <- scale_with_stats(tiv_te, robust = use_robust_scaling,
                                   stats = list(center=sc_tiv$center, scale=sc_tiv$scale))$Z
      X_tr_scaled <- cbind(X_tr_scaled, TIV_feat = as.numeric(tiv_tr_z))
      X_te_scaled <- cbind(X_te_scaled, TIV_feat = as.numeric(tiv_te_z))
      dbg("TIV added as a feature (column: TIV_feat).")
    }
    
    # Drop zero-var
    if (ncol(X_tr_scaled)) {
      keep <- apply(X_tr_scaled, 2, function(v) var(v, na.rm=TRUE) > 0)
      if (any(!keep)) {
        X_tr_scaled <- X_tr_scaled[, keep, drop=FALSE]
        X_te_scaled <- X_te_scaled[, keep, drop=FALSE]
      }
    }
    dbg("Post-scale: #feats non zero-var = %d", ncol(X_tr_scaled))
    
    # Rename ROIs safely
    orig_colnames <- colnames(X_tr_scaled)
    safe_colnames <- make.names(orig_colnames, unique = TRUE)
    roi_name_map  <- setNames(safe_colnames, orig_colnames)   # e.g: "Left-Hippocampus" -> "Left.Hippocampus"
    colnames(X_tr_scaled) <- safe_colnames
    colnames(X_te_scaled) <- safe_colnames
    
    feats_orig <- colnames(sc_tr$Z)
    center_roi_orig <- setNames(as.numeric(sc_tr$center[feats_orig]), feats_orig)
    scale_roi_orig  <- setNames(as.numeric(sc_tr$scale [feats_orig]), feats_orig)
    center_roi_safe <- setNames(center_roi_orig, roi_name_map[names(center_roi_orig)])
    scale_roi_safe  <- setNames(scale_roi_orig,  roi_name_map[names(scale_roi_orig)])
    
    pre_pca_colnames <- colnames(X_tr_scaled)
    center_all_prePCA <- setNames(rep(0, length(pre_pca_colnames)), pre_pca_colnames)
    scale_all_prePCA  <- setNames(rep(1, length(pre_pca_colnames)), pre_pca_colnames)
    roi_safe_only <- setdiff(pre_pca_colnames, "TIV_feat")
    center_all_prePCA[roi_safe_only] <- center_roi_safe[roi_safe_only]
    scale_all_prePCA [roi_safe_only] <- pmax(scale_roi_safe [roi_safe_only], 1e-12)
    if ("TIV_feat" %in% pre_pca_colnames && !is.null(sc_tiv)) {
      center_all_prePCA["TIV_feat"] <- as.numeric(sc_tiv$center)
      scale_all_prePCA ["TIV_feat"] <- ifelse(is.finite(sc_tiv$scale) && sc_tiv$scale!=0, as.numeric(sc_tiv$scale), 1)
    }
    
    # ------------------------------------------------------
    # Inner-CV
    set.seed(123)
    y_tr_all <- droplevels(train_data$label)
    folds <- caret::createFolds(y_tr_all, k = k_inner, list = TRUE, returnTrain = FALSE)
    
    best_auc_val <- -Inf; best_cfg <- NULL
    for (n_pca in c(0,10,20)) for (ntree in c(500)) for (nodesize in c(20,30,40))
      for (maxnodes in c(NA,40)) for (balance in c(FALSE,TRUE)) {
        
        auc_fold <- rep(NA_real_, length(folds))
        for (f in seq_along(folds)) {
          idx_va <- folds[[f]]; idx_tr <- setdiff(seq_len(nrow(X_tr_scaled)), idx_va)
          
          if (n_pca > 0 && ncol(X_tr_scaled) > 0) {
            pca_fit <- prcomp(X_tr_scaled[idx_tr, , drop=FALSE], center=FALSE, scale.=FALSE)
            n_comp  <- max(1, min(n_pca, ncol(pca_fit$x), length(idx_tr)-1))
            Z_tr <- as.data.frame(predict(pca_fit, X_tr_scaled[idx_tr, , drop=FALSE])[, 1:n_comp, drop=FALSE])
            Z_va <- as.data.frame(predict(pca_fit, X_tr_scaled[idx_va, , drop=FALSE])[, 1:n_comp, drop=FALSE])
          } else {
            Z_tr <- as.data.frame(X_tr_scaled[idx_tr, , drop=FALSE])
            Z_va <- as.data.frame(X_tr_scaled[idx_va, , drop=FALSE])
            n_comp <- ncol(Z_tr)
          }
          y_tr <- droplevels(y_tr_all[idx_tr]); y_va <- droplevels(y_tr_all[idx_va])
          if (length(unique(y_tr))<2 || length(unique(y_va))<2) next
          
          mtry <- max(1, round(sqrt(max(1, n_comp))))
          cls <- table(y_tr)
          cw  <- if (balance) setNames(as.numeric(max(cls)/cls), names(cls)) else NULL
          
          if (requireNamespace("ranger", quietly = TRUE)) {
            df_tr <- data.frame(y = y_tr, Z_tr, check.names = FALSE)
            mod <- ranger::ranger(
              y ~ .,
              data          = df_tr,
              probability   = TRUE,
              num.trees     = ntree,
              mtry          = min(mtry, ncol(Z_tr)),
              min.node.size = nodesize,
              max.depth     = if (is.na(maxnodes)) NULL else ceiling(log2(maxnodes)),
              class.weights = cw,
              seed          = 123
            )
            P_va   <- predict(mod, data = Z_va)$predictions
            pos    <- levels(y_tr)[2]
            scores <- get_pos_scores(P_va, pos)
          } else {
            mod <- randomForest::randomForest(
              x=Z_tr, y=y_tr,
              ntree=ntree, mtry=min(mtry, max(1, ncol(Z_tr))),
              nodesize=nodesize,
              maxnodes=if (is.na(maxnodes)) NULL else maxnodes,
              classwt=cw, keep.forest=TRUE
            )
            P_va   <- predict(mod, Z_va, type="prob")
            pos    <- levels(y_tr)[2]
            scores <- get_pos_scores(P_va, pos)
          }
          
          roc_obj <- tryCatch(pROC::roc(y_va, scores, levels=levels(y_va), direction="auto", quiet=TRUE),
                              error=function(e) NULL)
          if (!is.null(roc_obj)) auc_fold[f] <- as.numeric(pROC::auc(roc_obj))
        }
        
        auc_mean <- mean(auc_fold, na.rm=TRUE)
        if (is.finite(auc_mean) && auc_mean > best_auc_val) {
          best_auc_val <- auc_mean
          best_cfg <- list(n_pca=n_pca, ntree=ntree, nodesize=nodesize,
                           maxnodes=maxnodes, balance=balance)
        }
      }
    
    if (is.null(best_cfg)) { cat("Warning: No valid models in inner-CV. Skipping.\n"); next }
    cat(sprintf("Inner-CV best → n_pca=%d, ntree=%d, nodesize=%d, maxnodes=%s, balance=%s, avg.AUC=%.3f\n",
                best_cfg$n_pca, best_cfg$ntree, best_cfg$nodesize,
                ifelse(is.na(best_cfg$maxnodes),"NA",as.character(best_cfg$maxnodes)),
                best_cfg$balance, best_auc_val))
    
    # ------------------------------------------------------
    # Final PCA 
    pca <- NULL
    if (best_cfg$n_pca > 0 && ncol(X_tr_scaled) > 0) {
      pca <- prcomp(X_tr_scaled, center=FALSE, scale.=FALSE)
      n_comp <- max(1, min(best_cfg$n_pca, ncol(pca$x), nrow(X_tr_scaled)-1))
      X_tr_pca <- as.data.frame(predict(pca, X_tr_scaled)[, 1:n_comp, drop=FALSE])
      X_te_pca <- as.data.frame(predict(pca, X_te_scaled)[, 1:n_comp, drop=FALSE])
    } else {
      X_tr_pca <- as.data.frame(X_tr_scaled)
      X_te_pca <- as.data.frame(X_te_scaled)
      n_comp   <- ncol(X_tr_pca)
    }
    
    train_feature_names <- colnames(X_tr_pca)
    pca_used            <- !is.null(pca) && best_cfg$n_pca > 0
    tiv_in_design       <- "TIV_feat" %in% train_feature_names
    
    y_tr_final <- droplevels(train_data$label)
    pos <- levels(y_tr_final)[2]
    cls <- table(y_tr_final)
    cw  <- if (best_cfg$balance) setNames(as.numeric(max(cls)/cls), names(cls)) else NULL
    mtry_final <- max(1, round(sqrt(max(1, ncol(X_tr_pca)))))
    
    if (requireNamespace("ranger", quietly = TRUE)) {
      df_tr <- data.frame(y = y_tr_final, X_tr_pca, check.names = FALSE)
      final_mod <- ranger::ranger(
        y ~ .,
        data          = df_tr,
        probability   = TRUE,
        num.trees     = best_cfg$ntree,
        mtry          = min(mtry_final, ncol(X_tr_pca)),
        min.node.size = best_cfg$nodesize,
        max.depth     = if (is.na(best_cfg$maxnodes)) NULL else ceiling(log2(best_cfg$maxnodes)),
        class.weights = cw,
        seed          = 123
      )
      tr_scores_oob <- tryCatch(get_pos_scores(final_mod$predictions, pos), error=function(e) rep(NA_real_, nrow(X_tr_pca)))
      if (length(tr_scores_oob) != nrow(X_tr_pca)) tr_scores_oob <- rep(NA_real_, nrow(X_tr_pca))
      tr_scores_eval <- if (all(is.na(tr_scores_oob))) {
        get_pos_scores(predict(final_mod, data = X_tr_pca)$predictions, pos)
      } else tr_scores_oob
      te_scores <- get_pos_scores(predict(final_mod, data = X_te_pca)$predictions, pos)
    } else {
      final_mod <- randomForest::randomForest(
        x=X_tr_pca, y=y_tr_final,
        ntree=best_cfg$ntree, mtry=min(mtry_final, max(1, ncol(X_tr_pca))),
        nodesize=best_cfg$nodesize,
        maxnodes=if (is.na(best_cfg$maxnodes)) NULL else best_cfg$maxnodes,
        classwt=cw, keep.forest=TRUE
      )
      tr_votes <- tryCatch(final_mod$votes[, pos], error=function(e) rep(NA_real_, nrow(X_tr_pca)))
      tr_scores_eval <- if (all(is.na(tr_votes))) {
        predict(final_mod, X_tr_pca, type="prob")[, pos]
      } else tr_votes
      te_scores <- predict(final_mod, X_te_pca, type="prob")[, pos]
    }
    
    # ---- PCA loadings saved in .mat
    if (!is.null(pca) && best_cfg$n_pca > 0) {
      loadings_mat <- pca$rotation
      rn <- rownames(loadings_mat)
      take <- rn != "TIV_feat"
      loadings_mat <- loadings_mat[take, , drop = FALSE]
      roi_names_clean <- sub("^X", "", rownames(loadings_mat))
      
      n_comp_used <- n_comp
      if (ncol(loadings_mat) > n_comp_used) {
        loadings_mat <- loadings_mat[, 1:n_comp_used, drop = FALSE]
      }
      
      inv_map <- setNames(names(roi_name_map), unname(roi_name_map))
      roi_names_orig <- ifelse(rownames(loadings_mat) %in% names(inv_map),
                               inv_map[rownames(loadings_mat)],
                               rownames(loadings_mat))
      roi_names_orig <- as.character(roi_names_orig)
      
      out_load_mat <- file.path(output_base_dir, sprintf("pca_loadings_%s.mat", test_site))
      R.matlab::writeMat(
        out_load_mat,
        loadings = as.matrix(loadings_mat),     # double matrix [nROI x nPC]
        roi      = roi_names_orig,              # cellstr (nomi originali ROI)
        n_pca    = as.numeric(n_comp_used)      # scalar
      )
      cat(sprintf("Saved PCA loadings (.mat) → %s\n", out_load_mat))
    }
    
    # ------------------------------------------------------
    # TRAINING
    cat("\n--- TRAINING METRICS (OOB cutoff) ---\n")
    if (length(tr_scores_eval)) {
      qs_tr <- as.numeric(quantile(tr_scores_eval, probs = c(.05,.25,.50,.75,.95), na.rm=TRUE))
      cat(sprintf("[DEBUG %s]  TRAIN scores q=[%.3f, %.3f, %.3f, %.3f, %.3f]  \n",
                  format(Sys.time(), "%H:%M:%S"), qs_tr[1], qs_tr[2], qs_tr[3], qs_tr[4], qs_tr[5]))
    }
    roc_tr <- pROC::roc(y_tr_final, tr_scores_eval, levels=levels(y_tr_final), direction="auto", quiet=TRUE)
    dir_tr <- attr(roc_tr, "direction")
    tr_auc <- as.numeric(pROC::auc(roc_tr))
    best_cut <- choose_cutoff(roc_tr, tr_scores_eval, y_tr_final,
                              strategy = "target_sens", target_sens = 0.60)
    cat(sprintf("Training AUC (OOB): %.4f | cutoff=%.3f\n", tr_auc, best_cut))
    if (isTRUE(permute_train_auc)) {
      perm_out <- permutation_auc_test(y_tr_final, tr_scores_eval, n_permutations = n_perm, seed = perm_seed)
      cat(sprintf("Permutation AUC (TRAIN): AUC_obs=%.4f | p=%.4g | n=%d\n",
                  as.numeric(perm_out$auc), as.numeric(perm_out$p), n_perm))
    }
    
    tr_pred <- if (identical(dir_tr,"<")) {
      factor(ifelse(tr_scores_eval <= best_cut, pos, levels(y_tr_final)[1]), levels=levels(y_tr_final))
    } else {
      factor(ifelse(tr_scores_eval >= best_cut, pos, levels(y_tr_final)[1]), levels=levels(y_tr_final))
    }
    sc_trm <- safe_confusion(tr_pred, y_tr_final, positive=pos)
    cat(sprintf("[TRAIN] Counts: TN=%d FP=%d FN=%d TP=%d\n",
                sc_trm$counts["TN"], sc_trm$counts["FP"], sc_trm$counts["FN"], sc_trm$counts["TP"]))
    cat(sprintf("[TRAIN] Metrics: Acc=%.4f, Sens=%.4f, Spec=%.4f, BAC=%.4f, Prec=%.4f, F1=%.4f\n",
                sc_trm$metrics["Accuracy"], sc_trm$metrics["Sensitivity"], sc_trm$metrics["Specificity"],
                sc_trm$metrics["BalancedAccuracy"], sc_trm$metrics["Precision"], sc_trm$metrics["F1"]))
    
    # ------------------------------------------------------
    # TEST
    cat("\n--- TEST METRICS (on ", test_site, ") ---\n", sep="")
    if (length(te_scores)) {
      qs_te <- as.numeric(quantile(te_scores, probs = c(.05,.25,.50,.75,.95), na.rm=TRUE))
      cat(sprintf("[DEBUG %s]  TEST  scores q=[%.3f, %.3f, %.3f, %.3f, %.3f]  \n",
                  format(Sys.time(), "%H:%M:%S"), qs_te[1], qs_te[2], qs_te[3], qs_te[4], qs_te[5]))
    }
    te_pred <- if (identical(dir_tr,"<")) {
      factor(ifelse(te_scores <= best_cut, pos, levels(test_data$label)[1]), levels=levels(test_data$label))
    } else {
      factor(ifelse(te_scores >= best_cut, pos, levels(test_data$label)[1]), levels=levels(test_data$label))
    }
    if (length(unique(as.character(te_pred))) < 2) {
      cat("[WARN] Test predictions are single-class with primary cutoff. Trying percentile alignment...\n")
      q <- ecdf(tr_scores_eval)(best_cut); q <- min(max(q, 0.01), 0.99)
      thr_te <- as.numeric(quantile(te_scores, probs=q, na.rm=TRUE, type=8))
      cat(sprintf("[INFO] Percentile-align: q=%.3f -> test_cut=%.3f\n", q, thr_te))
      te_pred <- if (identical(dir_tr,"<")) {
        factor(ifelse(te_scores <= thr_te, pos, levels(test_data$label)[1]), levels=levels(test_data$label))
      } else {
        factor(ifelse(te_scores >= thr_te, pos, levels(test_data$label)[1]), levels=levels(test_data$label))
      }
      cat(sprintf("[INFO] Cutoff used on TEST: percentile_align(q=%.3f)\n", q))
    } else {
      cat(sprintf("[INFO] Cutoff used on TEST: primary(train_cut=%.3f)\n", best_cut))
    }
    
    sc_te <- safe_confusion(te_pred, test_data$label, positive=pos)
    cat(sprintf("[TEST ] Counts: TN=%d FP=%d FN=%d TP=%d\n",
                sc_te$counts["TN"], sc_te$counts["FP"], sc_te$counts["FN"], sc_te$counts["TP"]))
    cat(sprintf("[TEST ] Metrics: Acc=%.4f, Sens=%.4f, Spec=%.4f, BAC=%.4f, Prec=%.4f, F1=%.4f\n",
                sc_te$metrics["Accuracy"], sc_te$metrics["Sensitivity"], sc_te$metrics["Specificity"],
                sc_te$metrics["BalancedAccuracy"], sc_te$metrics["Precision"], sc_te$metrics["F1"]))
    
    roc_te <- tryCatch(pROC::roc(test_data$label, te_scores, levels=levels(test_data$label), direction="auto", quiet=TRUE),
                       error=function(e) NULL)
    auc_te <- if (!is.null(roc_te)) as.numeric(pROC::auc(roc_te)) else NA_real_
    cat(sprintf("Test AUC (on %s): %s\n", test_site, ifelse(is.na(auc_te),"NA",sprintf("%.4f",auc_te))))
    
    # ------------------------------------------------------
    # ROI permutation importance (TEST)
    if (isTRUE(compute_roi_importance) && length(feats)) {
      Xte_raw_roi <- as.data.frame(test_data[feats], check.names = FALSE)
      imp_df <- perm_importance_on_test(
        X_te_raw_roi    = Xte_raw_roi,
        y_te            = droplevels(test_data$label),
        center_roi      = setNames(as.numeric(sc_tr$center[feats]), feats),  # orig names
        scale_roi       = setNames(as.numeric(sc_tr$scale [feats]), feats),  # orig names
        pca_obj         = if (!is.null(pca) && best_cfg$n_pca > 0) pca else NULL,
        n_comp_keep     = n_comp,
        fit_final       = final_mod,
        pos_label       = pos,
        base_scores     = te_scores,
        tr_scores_eval  = tr_scores_eval,
        best_cut        = best_cut,
        n_reps          = n_perm_importance,
        roi_name_map    = roi_name_map,                   
        train_feature_names = train_feature_names,         
        include_TIV     = isTRUE(include_TIV_as_feature),
        tiv_te_raw      = if (isTRUE(include_TIV_as_feature) && "TIV" %in% names(test_data)) test_data$TIV else NULL,
        tiv_center      = if (!is.null(sc_tiv)) as.numeric(sc_tiv$center) else NULL,
        tiv_scale       = if (!is.null(sc_tiv)) as.numeric(sc_tiv$scale)  else NULL,
        tiv_in_design   = "TIV_feat" %in% train_feature_names,
        pca_input_colnames = if (!is.null(pca) && best_cfg$n_pca > 0) pre_pca_colnames else NULL,
        center_all_prePCA  = if (!is.null(pca) && best_cfg$n_pca > 0) center_all_prePCA else NULL,
        scale_all_prePCA   = if (!is.null(pca) && best_cfg$n_pca > 0) scale_all_prePCA  else NULL
      )
      out_imp <- file.path(output_base_dir, sprintf("roi_importance_test_%s.csv", test_site))
      write.csv(imp_df, out_imp, row.names = FALSE)
      
      imp_sorted <- imp_df[order(imp_df$dAUC, decreasing = TRUE), , drop = FALSE]
      roi_cell   <- as.character(imp_sorted$ROI)
      dAUC_vec   <- as.numeric(imp_sorted$dAUC)
      dBAC_vec   <- as.numeric(imp_sorted$dBAC)
      
      out_mat <- file.path(output_base_dir, sprintf("roi_importance_test_%s.mat", test_site))
      R.matlab::writeMat(
        out_mat,
        ROI        = roi_cell,   
        dAUC       = dAUC_vec,   
        dBAC       = dBAC_vec    
      )
      cat(sprintf("Saved ROI permutation importance (TEST, MAT) → %s\n", out_mat))
    }
    
    # Signed ROI weights for MATLAB plot
    imp_sorted <- imp_df[order(imp_df$dAUC, decreasing = TRUE), , drop = FALSE]
    roi_orig   <- as.character(imp_sorted$ROI)
    roi_safe   <- ifelse(roi_orig %in% names(roi_name_map), roi_name_map[roi_orig], roi_orig)
    
    common_safe <- intersect(colnames(X_te_scaled), as.character(roi_safe))
    
    if (length(common_safe) >= 1) {
      keep_idx <- match(common_safe, roi_safe)
      imp_use  <- imp_sorted[keep_idx, , drop = FALSE]
      
      S <- sapply(common_safe, function(cn) suppressWarnings(cor(X_te_scaled[, cn], te_scores, use = "pairwise")))
      S[!is.finite(S)] <- 0
      
      # signed weight: sign(cor) * dAUC  (you can change dAUC to dBAC if you prefer)
      w_signed <- as.numeric(sign(S)) * as.numeric(imp_use$dAUC)
      
      inv_map <- setNames(names(roi_name_map), unname(roi_name_map))  # safe -> orig
      roi_orig_for_mat <- ifelse(common_safe %in% names(inv_map), inv_map[common_safe], common_safe)
      
      ok <- roi_orig_for_mat != "TIV_feat"
      roi_orig_for_mat <- roi_orig_for_mat[ok]
      w_signed         <- w_signed[ok]
      
      # Save
      out_w_mat <- file.path(output_base_dir, sprintf("roi_weights_%s.mat", test_site))
      R.matlab::writeMat(
        out_w_mat,
        loadings_matrix         = matrix(w_signed, ncol = 1),
        loadings_rownames_clean = as.character(roi_orig_for_mat),
        n_pca_value             = 1
      )
      cat(sprintf("Saved signed ROI weights (.mat) → %s\n", out_w_mat))
    } else {
      cat("[WARN] No common ROIs between importance and X_te_scaled: skipping signed weight export.\n")
    }
    
    # Save predictions to csv
    preds_df <- data.frame(
      ID=test_data$ID, Site=test_site, True=test_data$label,
      Score=te_scores, Pred=te_pred, CutoffTrain=best_cut,
      n_pca=best_cfg$n_pca, ntree=best_cfg$ntree,
      nodesize=best_cfg$nodesize, maxnodes=best_cfg$maxnodes, balance=best_cfg$balance
    )
    write.csv(preds_df,
              file=file.path(output_base_dir, paste0("predictions_test_", test_site, ".csv")),
              row.names=FALSE)
    
    results[[test_site]] <- list(
      auc=auc_te,
      predictions=preds_df,
      train_metrics=sc_trm$metrics,
      test_metrics=sc_te$metrics
    )
    auc_vec <- c(auc_vec, auc_te)
  }
  
  cat("\n================================================\n")
  cat("FINAL LOSO-CV SUMMARY\n")
  cat("================================================\n")
  if (length(auc_vec)>0 && any(!is.na(auc_vec))) {
    cat(sprintf("Average Test AUC across all sites: %.4f\n", mean(auc_vec, na.rm=TRUE))); print(auc_vec)
  } else {
    cat("No valid AUCs computed (all splits skipped or invalid).\n")
  }
  
  return(results)
}

# =============================================================================
# RUN
# =============================================================================
loso_results <- run_loso_cv(
  datasets, output_base_dir,
  permute_train_auc = TRUE, n_perm = 1000, perm_seed = 42,
  residualize_covars = c("AGE","SEX"),
  include_TIV_as_feature = TRUE,
  use_robust_scaling = FALSE,
  compute_roi_importance = TRUE,
  n_perm_importance = 20
)

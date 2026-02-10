# 
# Script by Fulvia Campo - Greedy Stacking
#------------------------------------------------------------

# Config
base_dir      <- "/link/to/your/LOSO/folder/with/unimodal/predictions"
sites         <- c("COHORT1","COHORT2","COHORT3")
feature_names <- c("Feature1", "Feature2", "Feature3", "Feature4", "Feature5", "Feature6") #feature names
output_dir    <- "/link/to/your/output/directory"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Weights
w_auc <- 1
w_bac <- 0

# Meta-learner: elastic-net logistic regression
alpha_grid     <- seq(0, 1, by = 0.1)    # from ridge (0) to lasso (1)
nfolds_cv_base <- 5                      # will be clamped by minority class count
use_bagging    <- TRUE                   # bag the meta-learner across CV seeds
n_bags         <- 15

# Transformations / calibration applied to base scores (selected via grid)
transform_grid <- c("rank","zscore","none")
calib_grid     <- c(TRUE, FALSE)

# Optional non-linear feature expansion for the meta-learner
use_interactions <- TRUE   # add squared and pairwise interaction terms

# Subset search
selection_mode <- "forward"              # "forward" | "exhaustive"
k_max          <- 10
patience       <- 1
verbose_eval   <- TRUE

set.seed(123)

# Libraries
suppressPackageStartupMessages({
  library(pROC)
  library(glmnet)
})

# Utilities
# Escape a string for use inside a regex
esc_regex <- function(x) gsub("([][{}()+*^$|\\\\?.<>-])", "\\\\\\1", x)

# Build a map: feature_name -> named vector over sites with file paths
build_feature_files <- function(base_dir, feature_names, sites, verbose = TRUE) {
  all_files <- list.files(base_dir, full.names = TRUE)
  by_basename <- setNames(all_files, basename(all_files))
  if (verbose) cat(sprintf("[INFO] Scanning directory: %s (%d files)\n", base_dir, length(all_files)))
  out <- list()
  for (feat in feature_names) {
    feat_map <- setNames(rep(NA_character_, length(sites)), sites)
    fr <- esc_regex(feat)
    for (s in sites) {
      sr  <- esc_regex(s)
      # Pattern: FeatureName_predictions_test_SiteName.csv
      pat <- paste0("^", fr, "_predictions_test_", sr, "\\.csv$")
      cand <- names(by_basename)[grepl(pat, names(by_basename))]
      if (!length(cand)) {
        # case-insensitive fallback (in case of capitalization differences)
        pat_ci <- paste0("(?i)^", fr, "_predictions_test_", sr, "\\.csv$")
        cand <- names(by_basename)[grepl(pat_ci, names(by_basename), perl = TRUE)]
      }
      
      if (length(cand) >= 1) feat_map[s] <- by_basename[cand[1]]
    }
    if (any(!is.na(feat_map))) {
      out[[feat]] <- feat_map
      if (verbose) {
        have <- paste(names(feat_map)[!is.na(feat_map)], collapse = ", ")
        miss <- paste(names(feat_map)[is.na(feat_map)], collapse = ", ")
        cat(sprintf("[INFO] Feature '%s': %s%s\n",
                    feat,
                    if (nzchar(have)) paste0("found: ", have) else "no sites",
                    if (nzchar(miss)) paste0(" | missing: ", miss) else ""))
      }
    } else if (verbose) {
      cat(sprintf("[WARN] No files found for feature '%s'. Skipped.\n", feat))
    }
  }
  if (verbose) cat(sprintf("[INFO] %d candidate features.\n", length(out)))
  out
}

# Read a single prediction CSV and return a 3-column data.frame: (ID, True, <feat_name> = score)
read_pred_file <- function(fp, feat_name) {
  df <- tryCatch(read.csv(fp, stringsAsFactors = FALSE), error = function(e) NULL)
  if (is.null(df) || !all(c("ID", "True") %in% names(df))) return(NULL)
  score_col <- NULL
  for (cand in c("Score","score","Prob","prob","p","P")) if (cand %in% names(df)) { score_col <- cand; break }
  if (is.null(score_col)) {
    pos_col <- intersect(c("2","pos","positive"), names(df))
    if (length(pos_col) >= 1) score_col <- pos_col[1]
  }
  if (is.null(score_col)) return(NULL)
  out <- data.frame(ID=df$ID, True=df$True,
                    tmp=suppressWarnings(as.numeric(df[[score_col]])),
                    stringsAsFactors = FALSE)
  names(out)[3] <- feat_name
  out <- out[!is.na(out[[feat_name]]), , drop=FALSE]
  if (!nrow(out)) return(NULL)
  out
}

# Merge all available features for a given site into a single table by (ID, True)
build_site_table <- function(feature_files, site, verbose = TRUE) {
  pieces <- list()
  for (feat in names(feature_files)) {
    fp <- feature_files[[feat]][[site]]
    if (is.na(fp) || !nzchar(fp)) next
    rf <- read_pred_file(fp, feat)
    if (!is.null(rf)) pieces[[feat]] <- rf else if (verbose) cat(sprintf("[WARN] Failed to read: %s\n", fp))
  }
  if (!length(pieces)) return(NULL)
  merged <- Reduce(function(a,b) merge(a,b,by=c("ID","True"),all=FALSE), pieces)
  if (!nrow(merged)) return(NULL)
  merged$Site <- site
  merged
}

# Metrics & transformations
# AUC computation
safe_auc <- function(y, prob) {
  roc_obj <- tryCatch(pROC::roc(factor(as.character(y)), prob, direction="auto", quiet=TRUE),
                      error=function(e) NULL)
  if (is.null(roc_obj)) return(NA_real_)
  as.numeric(pROC::auc(roc_obj))
}

# Binary metrics given a threshold
binary_metrics <- function(y, prob, thr) {
  y <- factor(as.character(y)); labs <- sort(levels(y))
  if (length(labs) < 2) return(list(counts=c(TN=0,FP=0,FN=0,TP=0),
                                    metrics=c(Acc=NA,Sens=NA,Spec=NA,BAC=NA,Prec=NA,F1=NA)))
  pos <- labs[2]
  pred <- factor(ifelse(prob >= thr, pos, labs[1]), levels=labs)
  TN <- sum(pred==labs[1] & y==labs[1]); FP <- sum(pred==pos & y==labs[1])
  FN <- sum(pred==labs[1] & y==pos);     TP <- sum(pred==pos & y==pos)
  acc <- (TP+TN)/max(1, TN+FP+FN+TP); sens <- TP/max(1, TP+FN); spec <- TN/max(1, TN+FP)
  bac <- mean(c(sens,spec)); prec <- TP/max(1, TP+FP)
  f1  <- if ((prec+sens)>0) 2*prec*sens/(prec+sens) else NA_real_
  list(counts=c(TN=TN,FP=FP,FN=FN,TP=TP),
       metrics=c(Acc=acc,Sens=sens,Spec=spec,BAC=bac,Prec=prec,F1=f1))
}

# Train-derived Youden cutoff
pick_cutoff_youden <- function(y, scores) {
  y <- factor(as.character(y)); if (length(levels(y))<2) return(0.5)
  roc_obj <- tryCatch(pROC::roc(y, scores, direction="auto", quiet=TRUE), error=function(e) NULL)
  if (is.null(roc_obj)) return(0.5)
  thr <- tryCatch(as.numeric(pROC::coords(roc_obj, "best", best.method="youden", ret="threshold")),
                  error=function(e) NA_real_)
  if (!is.finite(thr)) thr <- 0.5
  thr
}

# Train-only transforms applied consistently to TRAIN/TEST
transform_pair <- function(tr, te, method=c("none","rank","zscore")) {
  method <- match.arg(method)
  if (method=="none") return(list(tr=tr, te=te))
  if (method=="rank") {
    F <- ecdf(tr)
    return(list(tr = F(tr), te = pmin(pmax(F(te), 0), 1)))
  }
  if (method=="zscore") {
    m <- mean(tr); s <- sd(tr); if (!is.finite(s) || s==0) s <- 1
    return(list(tr = (tr-m)/s, te = (te-m)/s))
  }
}

# Stratified fold IDs for glmnet cross-validation (balanced across classes)
make_stratified_foldid <- function(y, k) {
  ybin <- as.integer(as.factor(as.character(y)) == sort(unique(as.character(y)))[2])
  idx_pos <- which(ybin == 1); idx_neg <- which(ybin == 0)
  k <- max(3, min(k, length(idx_pos), length(idx_neg)))
  idx_pos <- sample(idx_pos); idx_neg <- sample(idx_neg)
  foldid <- integer(length(ybin))
  foldid[idx_pos] <- (seq_along(idx_pos) - 1) %% k + 1
  foldid[idx_neg] <- (seq_along(idx_neg) - 1) %% k + 1
  foldid
}

# Non-linear expansion for the meta-learner
# Adds squared terms and pairwise interactions to a (transformed/calibrated) feature matrix.
expand_interactions <- function(X) {
  if (ncol(X) == 0) return(X)
  cols <- colnames(X); out <- as.data.frame(X)
  # Quadratic terms
  for (j in seq_along(cols)) out[[paste0(cols[j], "_sq")]] <- X[,j]^2
  # Pairwise interactions
  if (ncol(X) >= 2) {
    for (i in seq_len(ncol(X)-1)) for (j in (i+1):ncol(X)) {
      out[[paste0(cols[i], "_x_", cols[j])]] <- X[,i] * X[,j]
    }
  }
  as.matrix(out)
}

# Data Loading
feature_files <- build_feature_files(base_dir, feature_names, sites, verbose=TRUE)

site_tables <- list()
for (s in sites) {
  st <- build_site_table(feature_files, s, verbose=TRUE)
  if (!is.null(st)) {
    site_tables[[s]] <- st
    cat(sprintf("[INFO] Site %s: %d rows, %d features.\n",
                s, nrow(st), length(setdiff(names(st), c("ID","True","Site")))))
  } else {
    cat(sprintf("[WARN] Site %s: no usable rows.\n", s))
  }
}
usable_sites <- names(site_tables)
if (length(usable_sites) < 2) stop("Too few sites with valid data for LOSO.")

# Only keep features that exist in ALL usable sites
feats_per_site <- lapply(site_tables, function(df) setdiff(names(df), c("ID","True","Site")))
feats_common_all <- Reduce(intersect, feats_per_site)
feature_pool <- intersect(feature_names, feats_common_all)
cat(sprintf("[INFO] Features present in ALL sites: %d -> %s\n",
            length(feature_pool), paste(feature_pool, collapse=", ")))
if (length(feature_pool) < 1) stop("No feature present in all sites.")

# META-LEARNER: fit + predict 
# Returns train/test probabilities for the meta-learner, optionally bagged
fit_predict_meta <- function(X_tr, y_tr, X_te, site_tr,
                             alpha_grid, nfolds_cv_base,
                             use_bagging=TRUE, n_bags=5) {
  y_tr <- factor(as.character(y_tr)); labs <- sort(levels(y_tr)); pos <- labs[2]
  ynum <- as.integer(y_tr==pos)
  npos <- sum(ynum==1); nneg <- sum(ynum==0)
  if (min(npos, nneg) < 2) return(list(prob_tr=rep(0.5,length(ynum)), prob_te=rep(0.5,nrow(X_te))))
  
  do_one <- function(seed) {
    set.seed(seed)
    best <- NULL; best_auc_tr <- -Inf
    use_site_cv <- length(unique(site_tr)) >= 3   # site-wise CV if enough sites; else stratified CV
    for (a in alpha_grid) {
      local_best <- NULL
      if (min(npos,nneg) >= 3) {
        if (use_site_cv) {
          foldid <- as.integer(factor(site_tr))  # site-wise folds to reduce leakage
          cvfit <- tryCatch(glmnet::cv.glmnet(X_tr, ynum, family="binomial", alpha=a,
                                              type.measure="auc", foldid=foldid),
                            error=function(e) NULL)
        } else {
          foldid <- make_stratified_foldid(y_tr, min(nfolds_cv_base, npos, nneg))
          cvfit <- tryCatch(glmnet::cv.glmnet(X_tr, ynum, family="binomial", alpha=a,
                                              type.measure="auc", foldid=foldid),
                            error=function(e) NULL)
        }
        if (!is.null(cvfit)) {
          lambda_use <- cvfit$lambda.min
          fit <- glmnet::glmnet(X_tr, ynum, family="binomial", alpha=a, lambda=lambda_use)
          prob_tr <- as.numeric(predict(fit, newx=X_tr, type="response"))
          auc_tr  <- safe_auc(y_tr, prob_tr)
          local_best <- list(alpha=a, lambda=lambda_use, fit=fit, prob_tr=prob_tr, auc_tr=auc_tr)
        }
      }
      if (!is.null(local_best) && is.finite(local_best$auc_tr) && local_best$auc_tr > best_auc_tr) {
        best_auc_tr <- local_best$auc_tr
        best <- local_best
      }
    }
    if (is.null(best)) {
      # fallback: weak ridge
      fit <- glmnet::glmnet(X_tr, ynum, family="binomial", alpha=0, lambda=0.01)
      prob_tr <- as.numeric(predict(fit, newx=X_tr, type="response"))
      list(prob_tr=prob_tr, prob_te=as.numeric(predict(fit, newx=X_te, type="response")))
    } else {
      list(prob_tr=best$prob_tr, prob_te=as.numeric(predict(best$fit, newx=X_te, type="response")))
    }
  }
  
  if (!isTRUE(use_bagging) || n_bags<=1) return(do_one(123))
  bags <- lapply(1:n_bags, function(b) do_one(100 + b))
  prob_tr <- Reduce("+", lapply(bags, `[[`, "prob_tr")) / n_bags
  prob_te <- Reduce("+", lapply(bags, `[[`, "prob_te")) / n_bags
  list(prob_tr=prob_tr, prob_te=prob_te)
}

# Evaluate a subset (with model selection)
# Runs LOSO with current subset, scans transform+calibration grid, returns best-config score
eval_subset <- function(subset_feats, verbose = FALSE) {
  if (!length(subset_feats)) {
    if (verbose_eval || verbose) cat("[EVAL] Empty subset.\n")
    return(list(score=NA, mean_auc=NA, mean_bac=NA, per_site=NULL,
                best_transform=NULL, best_calib=NULL))
  }
  best_cfg <- list(score=-Inf, mean_auc=NA, mean_bac=NA,
                   per_site=NULL, trf=NULL, calib=NULL)
  
  for (trf in transform_grid) for (calib in calib_grid) {
    aucs <- c(); bacs <- c(); per_site <- list()
    
    for (test_site in usable_sites) {
      train_sites <- setdiff(usable_sites, test_site)
      ok_build <- TRUE
      train_df <- tryCatch({
        do.call(rbind, lapply(train_sites, function(s) {
          df <- site_tables[[s]][, c("ID","True", subset_feats), drop=FALSE]
          df$Site <- s; df
        }))
      }, error=function(e) { ok_build <<- FALSE; if (verbose_eval||verbose) cat(sprintf("[SKIP %s] failed to build TRAIN: %s\n", test_site, e$message)); NULL })
      test_df <- tryCatch({
        site_tables[[test_site]][, c("ID","True", subset_feats), drop=FALSE]
      }, error=function(e) { ok_build <<- FALSE; if (verbose_eval||verbose) cat(sprintf("[SKIP %s] failed to build TEST: %s\n", test_site, e$message)); NULL })
      if (!ok_build || !nrow(train_df) || !nrow(test_df)) next
      
      y_tr  <- factor(as.character(train_df$True))
      y_te  <- factor(as.character(test_df$True))
      labs  <- sort(union(levels(y_tr), levels(y_te)))
      if (length(labs) < 2) { if (verbose_eval||verbose) cat(sprintf("[SKIP %s] <2 classes\n", test_site)); next }
      y_tr <- factor(as.character(y_tr), levels=labs)
      y_te <- factor(as.character(y_te), levels=labs)
      pos  <- labs[2]
      
      X_tr <- as.matrix(train_df[, subset_feats, drop=FALSE])
      X_te <- as.matrix(test_df[,  subset_feats, drop=FALSE])
      
      # train-only transforms
      for (j in seq_len(ncol(X_tr))) {
        tp <- transform_pair(X_tr[,j], X_te[,j], trf)
        X_tr[,j] <- tp$tr; X_te[,j] <- tp$te
      }
      # optional univariate calibration (Platt scaling)
      if (calib) {
        ynum <- as.integer(y_tr==pos)
        for (j in seq_len(ncol(X_tr))) {
          df1 <- data.frame(y=ynum, s=X_tr[,j])
          fit1 <- tryCatch(glm(y ~ s, family=binomial(), data=df1), error=function(e) NULL)
          if (!is.null(fit1)) {
            X_tr[,j] <- as.numeric(predict(fit1, newdata=data.frame(s=X_tr[,j]), type="response"))
            X_te[,j] <- as.numeric(predict(fit1, newdata=data.frame(s=X_te[,j]), type="response"))
          }
        }
      }
      
      # optional non-linear expansion
      if (isTRUE(use_interactions)) {
        X_tr <- expand_interactions(X_tr)
        X_te <- expand_interactions(X_te)
      }
      
      # Fit meta-learner (bagged) and predict
      fp <- fit_predict_meta(X_tr, y_tr, X_te, site_tr=train_df$Site,
                             alpha_grid=alpha_grid, nfolds_cv_base=nfolds_cv_base,
                             use_bagging=use_bagging, n_bags=n_bags)
      prob_tr <- fp$prob_tr; prob_te <- fp$prob_te
      
      # LOSO evaluation on TEST using percentile-aligned threshold from TRAIN
      thr_tr <- pick_cutoff_youden(y_tr, prob_tr)
      q      <- ecdf(prob_tr)(thr_tr); q <- min(max(q,0.01),0.99)
      thr_te <- as.numeric(quantile(prob_te, probs=q, na.rm=TRUE, type=8)); if (!is.finite(thr_te)) thr_te <- thr_tr
      met_te <- binary_metrics(y_te, prob_te, thr_te)
      auc_te <- safe_auc(y_te, prob_te)
      
      if (verbose_eval||verbose) cat(sprintf("[EVAL %s] subset={%s} | trf=%s calib=%s | AUC=%.4f | BAC=%.4f\n",
                                             test_site, paste(subset_feats, collapse="+"),
                                             trf, calib, auc_te, met_te$metrics["BAC"]))
      aucs <- c(aucs, auc_te); bacs <- c(bacs, met_te$metrics["BAC"])
      per_site[[test_site]] <- list(auc=auc_te, bac=met_te$metrics["BAC"], q=q)
    } # sites
    
    if (length(aucs)) {
      mean_auc <- mean(aucs, na.rm=TRUE); mean_bac <- mean(bacs, na.rm=TRUE)
      sc <- w_auc*mean_auc + w_bac*mean_bac
      if (is.finite(sc) && sc > best_cfg$score) {
        best_cfg <- list(score=sc, mean_auc=mean_auc, mean_bac=mean_bac,
                         per_site=per_site, trf=trf, calib=calib)
      }
    }
  } # trf/calib
  
  if (!is.finite(best_cfg$score)) {
    return(list(score=NA, mean_auc=NA, mean_bac=NA, per_site=NULL))
  }
  if (verbose_eval || verbose) cat(sprintf("[EVAL] Best transform=%s | calib=%s | mean AUC=%.4f | mean BAC=%.4f\n",
                                           best_cfg$trf, best_cfg$calib, best_cfg$mean_auc, best_cfg$mean_bac))
  # Persist the best transform/calibration choice for the final stage
  assign("score_transform", best_cfg$trf, envir = .GlobalEnv)
  assign("calibrate_features", best_cfg$calib, envir = .GlobalEnv)
  list(score=best_cfg$score, mean_auc=best_cfg$mean_auc, mean_bac=best_cfg$mean_bac, per_site=best_cfg$per_site)
}

# SFFS: forward + backward floating pruning
forward_floating_selection <- function(pool, k_max, patience=1) {
  selected <- character(0)
  best_score <- -Inf
  no_improve <- 0
  repeat {
    if (length(selected) >= k_max || length(setdiff(pool, selected))==0) break
    candidates <- setdiff(pool, selected)
    trial_res <- lapply(candidates, function(f) eval_subset(c(selected, f)))
    scores <- sapply(trial_res, function(x) x$score)
    best_idx <- which.max(scores)
    if (!length(best_idx) || !is.finite(scores[best_idx])) break
    if (scores[best_idx] > best_score + 1e-6) {
      selected <- c(selected, candidates[best_idx])
      best_score <- scores[best_idx]
      no_improve <- 0
      cat(sprintf("[FS+] +%s  | score=%.4f (AUC=%.4f, BAC=%.4f)\n",
                  tail(selected,1),
                  trial_res[[best_idx]]$score,
                  trial_res[[best_idx]]$mean_auc,
                  trial_res[[best_idx]]$mean_bac))
      # Floating backward step: attempt to drop any selected feature if it improves the score
      improved <- TRUE
      while (improved && length(selected) > 1) {
        improved <- FALSE
        drop_scores <- sapply(selected, function(rem) {
          ev <- eval_subset(setdiff(selected, rem))
          if (is.finite(ev$score)) ev$score else -Inf
        })
        best_drop <- which.max(drop_scores)
        if (length(best_drop) && drop_scores[best_drop] > best_score + 1e-6) {
          rem <- selected[best_drop]
          selected <- setdiff(selected, rem)
          best_score <- drop_scores[best_drop]
          improved <- TRUE
          cat(sprintf("[FS-]  -%s  | new score=%.4f\n", rem, best_score))
        }
      }
    } else {
      no_improve <- no_improve + 1
      cat(sprintf("[FS] no improvement (best=%.4f). Patience=%d/%d\n",
                  best_score, no_improve, patience))
      if (no_improve >= patience) break
      selected <- c(selected, candidates[best_idx])
      best_score <- max(best_score, scores[best_idx])
    }
  }
  final_eval <- eval_subset(selected, verbose=TRUE)
  list(selected=selected, eval=final_eval)
}

forward_selection <- function(pool, k_max, patience=1) {
  # Thin wrapper to allow switching back to simple forward if needed
  forward_floating_selection(pool, k_max, patience)
}

exhaustive_search <- function(pool, k_max) {
  best <- list(score=-Inf, subset=NULL, eval=NULL)
  for (k in 1:min(k_max, length(pool))) {
    cmb <- combn(pool, k, simplify=FALSE)
    for (ss in cmb) {
      ev <- eval_subset(ss)
      if (is.finite(ev$score) && ev$score > best$score) {
        best <- list(score=ev$score, subset=ss, eval=ev)
        cat(sprintf("[EXH] k=%d  best=%.4f | subset={%s}\n",
                    k, ev$score, paste(ss, collapse=", ")))
      }
    }
  }
  list(selected=best$subset, eval=best$eval)
}

# Run Search
if (selection_mode == "forward") {
  sel <- forward_selection(feature_pool, k_max=k_max, patience=patience)
} else {
  sel <- exhaustive_search(feature_pool, k_max=k_max)
}

cat("\n=========================\nBEST SUBSET (stacking)\n=========================\n")
if (length(sel$selected)) {
  cat("Features: ", paste(sel$selected, collapse=", "), "\n", sep="")
  cat(sprintf("Score=%.4f | mean AUC=%.4f | mean BAC=%.4f\n",
              sel$eval$score, sel$eval$mean_auc, sel$eval$mean_bac))
  if (!is.null(sel$eval$per_site)) {
    for (s in names(sel$eval$per_site)) {
      ps <- sel$eval$per_site[[s]]
      cat(sprintf("  - %s: AUC=%.4f | BAC=%.4f | q=%s\n",
                  s, ps$auc, ps$bac,
                  ifelse(is.null(ps$q) || is.na(ps$q),"NA",sprintf("%.3f",ps$q))))
    }
  }
} else {
  cat("No valid subset found.\n")
}

# Save selection summary
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
saveRDS(list(
  config = list(
    w_auc=w_auc, w_bac=w_bac,
    alpha_grid=alpha_grid, nfolds_cv_base=nfolds_cv_base,
    use_bagging=use_bagging, n_bags=n_bags,
    use_interactions=use_interactions,
    selection_mode=selection_mode, k_max=k_max, patience=patience,
    feature_pool=feature_pool, sites=usable_sites,
    transform_grid=transform_grid, calib_grid=calib_grid
  ),
  result = sel
), file = file.path(output_dir, "stack_feature_selection.rds"))

# Finalization (re-run with best subset)
final_feats <- sel$selected
stopifnot(length(final_feats) >= 1)

final_dir <- file.path(output_dir, "FINAL_STACK")
dir.create(final_dir, showWarnings = FALSE, recursive = TRUE)

final_results <- list(); auc_vec <- c()

for (test_site in usable_sites) {
  cat("\n================================================\n")
  cat(sprintf("FINAL LOSO: Train!=%s  |  Test=%s\n", test_site, test_site))
  cat("================================================\n")
  
  train_sites <- setdiff(usable_sites, test_site)
  train_df <- do.call(rbind, lapply(train_sites, function(s) {
    df <- site_tables[[s]][, c("ID","True", final_feats), drop = FALSE]; df$Site <- s; df
  }))
  test_df  <- site_tables[[test_site]][, c("ID","True", final_feats), drop = FALSE]
  
  y_tr <- factor(as.character(train_df$True))
  y_te <- factor(as.character(test_df$True))
  labs <- sort(union(levels(y_tr), levels(y_te)))
  y_tr <- factor(as.character(y_tr), levels = labs)
  y_te <- factor(as.character(y_te), levels = labs)
  if (length(labs) < 2) { message(sprintf("[SKIP %s] <2 classes", test_site)); next }
  pos  <- labs[2]
  
  X_tr_raw <- as.matrix(train_df[, final_feats, drop = FALSE])
  X_te_raw <- as.matrix(test_df[,  final_feats, drop = FALSE])
  
  # Retrieve best transform/calibration chosen during selection
  if (!exists("score_transform")) score_transform <- "rank"
  if (!exists("calibrate_features")) calibrate_features <- TRUE
  
  # Train-only transforms
  X_tr <- X_tr_raw; X_te <- X_te_raw
  for (j in seq_len(ncol(X_tr))) {
    tp <- transform_pair(X_tr[, j], X_te[, j], score_transform)
    X_tr[, j] <- tp$tr; X_te[, j] <- tp$te
  }
  # Optional univariate Platt calibration
  if (isTRUE(calibrate_features)) {
    ynum <- as.integer(y_tr == pos)
    for (j in seq_len(ncol(X_tr))) {
      df1 <- data.frame(y = ynum, s = X_tr[, j])
      fit1 <- tryCatch(glm(y ~ s, family = binomial(), data = df1), error = function(e) NULL)
      if (!is.null(fit1)) {
        X_tr[, j] <- as.numeric(predict(fit1, newdata = data.frame(s = X_tr[, j]), type = "response"))
        X_te[, j] <- as.numeric(predict(fit1, newdata = data.frame(s = X_te[, j]), type = "response"))
      }
    }
  }
  # Optional non-linear expansion
  if (isTRUE(use_interactions)) {
    X_tr <- expand_interactions(X_tr)
    X_te <- expand_interactions(X_te)
  }
  
  # Meta-learner fit (bagged) and predict
  fp <- fit_predict_meta(X_tr, y_tr, X_te, site_tr=train_df$Site,
                         alpha_grid=alpha_grid, nfolds_cv_base=nfolds_cv_base,
                         use_bagging=use_bagging, n_bags=n_bags)
  prob_tr <- fp$prob_tr; prob_te <- fp$prob_te
  
  # TEST threshold from TRAIN percentile alignment
  thr_tr <- pick_cutoff_youden(y_tr, prob_tr)
  q      <- ecdf(prob_tr)(thr_tr)
  thr_te <- as.numeric(quantile(prob_te, probs = q, na.rm = TRUE, type = 8))
  if (!is.finite(thr_te)) thr_te <- thr_tr
  
  met_te <- binary_metrics(y_te, prob_te, thr_te)
  auc_te <- safe_auc(y_te, prob_te)
  
  cat(sprintf("[FINAL %s] AUC=%.4f | BAC=%.4f | Acc=%.4f\n",
              test_site, auc_te, met_te$metrics["BAC"], met_te$metrics["Acc"]))
  
  out_df <- data.frame(
    ID    = test_df$ID,
    Site  = test_site,
    True  = y_te,
    Score = prob_te,
    Pred  = ifelse(prob_te >= thr_te, pos, labs[1]),
    stringsAsFactors = FALSE
  )
  write.csv(out_df,
            file = file.path(final_dir, sprintf("stack_FINAL_predictions_test_%s.csv", test_site)),
            row.names = FALSE)
  
  final_results[[test_site]] <- list(
    auc = auc_te,
    bac = met_te$metrics["BAC"],
    acc = met_te$metrics["Acc"],
    q   = q
  )
  auc_vec <- c(auc_vec, auc_te)
}

cat("\n=========================\nFINAL STACK — SUMMARY\n=========================\n")
if (length(auc_vec) && any(is.finite(auc_vec))) {
  cat(sprintf("Average Test AUC across sites: %.4f\n", mean(auc_vec, na.rm = TRUE)))
  print(auc_vec)
} else {
  cat("No valid AUC values computed.\n")
}
saveRDS(final_results, file = file.path(final_dir, "final_stack_results.rds"))

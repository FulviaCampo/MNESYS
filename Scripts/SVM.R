# Script by Fulvia Campo — Unimodal pipeline: SVM with nested grid search + PCA + SMOTE

# Configuration for dataset identifiers
run_id      <- "Cohort2A_Degree"
run_id_test <- "Cohort2B_Degree"

# === Load required libraries ===
suppressPackageStartupMessages({
  library(R.matlab)
  library(DMwR)
  library(e1071)
  library(caret)
  library(pROC)
  library(ggplot2)
})

# Utility: regress AGE/SEX (residuals)
regress_covariates <- function(feature_column, covariates_df) {
  model <- lm(feature_column ~ covariates_df$AGE + covariates_df$SEX,
              na.action = na.exclude)
  residuals(model)
}

# SMOTE
equalize_smote_balanced <- function(data, label_name) {
  tbl <- table(data[[label_name]])
  if (length(tbl) != 2) stop("SMOTE: the label must have exactly two classes.")
  
  minority <- names(tbl)[which.min(tbl)]
  majority <- names(tbl)[which.max(tbl)]
  n_min <- tbl[minority]
  n_max <- tbl[majority]
  
  perc_over  <- round(((n_max - n_min) / n_min) * 100)
  synthetic  <- floor((perc_over / 100) * n_min)
  
  if (synthetic <= 0) {
    warning("SMOTE: no synthetic samples created, classes already balanced enough.")
    return(data)
  }
  
  perc_under <- round((n_max / synthetic) * 100)
  
  data$.__smote_label <- factor(
    ifelse(data[[label_name]] == minority, "minority", "majority"),
    levels = c("minority", "majority")
  )
  
  sm <- SMOTE(.__smote_label ~ ., data = data,
              perc.over = perc_over, perc.under = perc_under)
  
  sm[[label_name]] <- ifelse(sm$.__smote_label == "minority", minority, majority)
  sm[[label_name]] <- factor(sm[[label_name]], levels = c("1","2"))
  sm$.__smote_label <- NULL
  
  sm
}

# Permutation AUC test
permutation_auc_test <- function(true_labels, predicted_scores,
                                 n_permutations = 1000, seed = 42,
                                 levels_fixed = c("1","2"), direction = "<") {
  set.seed(seed)
  
  true_labels <- factor(as.character(true_labels), levels = levels_fixed)
  auc_null <- numeric(n_permutations)
  
  for (i in seq_len(n_permutations)) {
    shuffled_labels <- sample(true_labels)
    roc_perm <- tryCatch(
      roc(shuffled_labels, predicted_scores,
          levels = levels_fixed, direction = direction, quiet = TRUE),
      error = function(e) NA
    )
    auc_null[i] <- ifelse(is.na(roc_perm), NA, as.numeric(auc(roc_perm)))
  }
  
  auc_null <- na.omit(auc_null)
  roc_obs  <- roc(true_labels, predicted_scores,
                  levels = levels_fixed, direction = direction, quiet = TRUE)
  auc_obs  <- as.numeric(auc(roc_obs))
  
  p_val <- (sum(auc_null >= auc_obs) + 1) / (length(auc_null) + 1)
  
  cat(sprintf("Observed AUC = %.4f — Mean null AUC = %.4f — p = %.4f\n",
              auc_obs, mean(auc_null), p_val))
  
  df_hist <- data.frame(auc = auc_null)
  plot <- ggplot(df_hist, aes(x = auc)) +
    geom_histogram(aes(y = after_stat(density)), bins = 30,
                   fill = "lightgray", color = "black") +
    geom_vline(xintercept = auc_obs, color = "red",
               linetype = "dashed", linewidth = 1.2) +
    annotate("text", x = auc_obs + 0.01, y = Inf,
             label = paste("Observed AUC\n", round(auc_obs, 3)),
             vjust = 1.5, hjust = 0, color = "red", size = 5) +
    annotate("text", x = min(auc_null), y = Inf,
             label = paste("Permutation p =", round(p_val, 4)),
             vjust = 1.5, hjust = 0, size = 5) +
    labs(x = "AUC (from shuffled labels)", y = "Density") +
    theme_classic()
  
  list(p = p_val, auc = auc_obs, plot = plot)
}

# ____________________________________________________
# TRAINING FUNCTION
train_pipeline <- function(mat_path, output_dir,
                           svm_kernels      = c("linear", "radial"),
                           svm_costs        = c(0.01, 0.1, 1, 10),
                           n_pca_candidates = seq(2, 20, 2),
                           pos_lab          = "2") {
  
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  mat <- readMat(mat_path)
  df  <- data.frame(mat$Cog, check.names = FALSE)
  colnames(df) <- unlist(mat$CogNames)
  
  df$AGE   <- as.numeric(mat$Cov[, 1])
  df$SEX   <- as.factor(mat$Cov[, 2])
  df$ID    <- unlist(mat$ID)
  df$label <- as.factor(unlist(mat$LABEL))
  df$label <- factor(df$label, levels = c("1","2"))
  
  feats <- setdiff(names(df), c("SEX", "AGE", "ID", "label"))
  
  okCols <- colMeans(!is.na(df[feats])) > 0.4
  feats  <- feats[okCols]
  df     <- df[c("AGE", "SEX", "ID", "label", feats)]
  
  okRows <- rowMeans(!is.na(df[feats])) > 0.8
  df     <- df[okRows, ]
  
  stopifnot(identical(levels(df$label), c("1","2")))
  
  labels <- df$label
  set.seed(42)
  folds  <- createFolds(labels, k = 5)
  
  best_auc    <- -Inf
  best_params <- list(n_pca = NA, kernel = NA, cost = NA)
  
  cat("Starting nested CV grid search...\n")
  for (n_pca in n_pca_candidates) {
    for (kernel in svm_kernels) {
      for (cost in svm_costs) {
        
        aucs <- c()
        
        for (i in seq_along(folds)) {
          tr_idx <- setdiff(seq_len(nrow(df)), folds[[i]])
          te_idx <- folds[[i]]
          
          df_tr <- df[tr_idx, ]
          df_te <- df[te_idx, ]
          
          # regress covariates within each split
          for (fn in feats) {
            df_tr[[fn]] <- regress_covariates(df_tr[[fn]], df_tr)
            df_te[[fn]] <- regress_covariates(df_te[[fn]], df_te)
          }
          
          # z-score using training stats only
          mean_tr <- sapply(df_tr[feats], mean, na.rm = TRUE)
          sd_tr   <- sapply(df_tr[feats], sd,   na.rm = TRUE)
          scale_z <- function(x, m, s) { y <- (x - m) / s; y[!is.finite(y)] <- 0; y }
          
          X_tr <- as.data.frame(mapply(scale_z, df_tr[feats], mean_tr, sd_tr, SIMPLIFY = FALSE))
          X_te <- as.data.frame(mapply(scale_z, df_te[feats], mean_tr, sd_tr, SIMPLIFY = FALSE))
          
          # remove zero-variance + correlated
          vars <- sapply(X_tr, var, na.rm = TRUE)
          X_tr <- X_tr[vars > 0]
          if (ncol(X_tr) == 0) next
          
          rem  <- findCorrelation(cor(X_tr), cutoff = 0.7)
          if (length(rem) > 0) X_tr <- X_tr[-rem]
          X_te <- X_te[names(X_tr)]
          if (ncol(X_tr) == 0) next
          
          # PCA
          pca    <- prcomp(X_tr, center = TRUE, scale. = TRUE)
          n_comp <- min(n_pca, ncol(pca$x), nrow(X_tr) - 1)
          if (n_comp <= 0) next
          
          X_tr_pca <- as.data.frame(pca$x[, 1:n_comp, drop = FALSE])
          X_te_pca <- as.data.frame(predict(pca, X_te)[, 1:n_comp, drop = FALSE])
          
          # SMOTE on training fold only
          df_smp <- tryCatch(
            equalize_smote_balanced(data.frame(X_tr_pca, label = df_tr$label), "label"),
            error = function(e) data.frame(X_tr_pca, label = df_tr$label)
          )
          df_smp$label <- factor(df_smp$label, levels = c("1","2"))  # <<< FIX
          
          mod <- svm(
            x = df_smp[-ncol(df_smp)], y = df_smp$label,
            kernel = kernel, cost = cost,
            probability = TRUE
          )
          
          pr    <- predict(mod, X_te_pca, probability = TRUE)
          probs <- attr(pr, "probabilities")[, pos_lab]   # <<< FIX (explicit positive)
          roc_o <- tryCatch(
            roc(df_te$label, probs, levels = c("1","2"), direction = "<", quiet = TRUE),
            error = function(e) NULL
          )
          if (!is.null(roc_o)) aucs <- c(aucs, as.numeric(auc(roc_o)))
        }
        
        if (length(aucs) == length(folds)) {
          ma <- mean(aucs)
          cat(sprintf("n_pca=%d kernel=%s cost=%.3f -> CV-AUC=%.4f\n", n_pca, kernel, cost, ma))
          if (ma > best_auc) {
            best_auc    <- ma
            best_params <- list(n_pca = n_pca, kernel = kernel, cost = cost)
          }
        }
      }
    }
  }
  
  cat(sprintf(">> Best params: n_pca=%d kernel=%s cost=%.3f (CV-AUC=%.4f)\n\n",
              best_params$n_pca, best_params$kernel, best_params$cost, best_auc))
  
  
  # ____________________________________________________
  # Final training on the entire dataset
  for (fn in feats) df[[fn]] <- regress_covariates(df[[fn]], df)
  
  mean_all <- sapply(df[feats], mean, na.rm = TRUE)
  sd_all   <- sapply(df[feats], sd,   na.rm = TRUE)
  scale_z  <- function(x, m, s) { y <- (x - m) / s; y[!is.finite(y)] <- 0; y }
  
  X_all <- as.data.frame(mapply(scale_z, df[feats], mean_all, sd_all, SIMPLIFY = FALSE))
  
  vars_f <- sapply(X_all, var, na.rm = TRUE)
  X_all  <- X_all[vars_f > 0]
  
  rem_f  <- findCorrelation(cor(X_all), cutoff = 0.7)
  if (length(rem_f) > 0) X_all <- X_all[-rem_f]
  
  pca_fin <- prcomp(X_all, center = TRUE, scale. = TRUE)
  ncf     <- min(best_params$n_pca, ncol(pca_fin$x), nrow(X_all) - 1)
  
  X_pca_fin <- as.data.frame(pca_fin$x[, 1:ncf, drop = FALSE])
  
  df_fin <- equalize_smote_balanced(data.frame(X_pca_fin, label = df$label), "label")
  df_fin$label <- factor(df_fin$label, levels = c("1","2"))  # <<< FIX
  
  cat("DEBUG: dimensions after SMOTE:\n")
  cat(sprintf("nrow(df_fin) = %d\n", nrow(df_fin)))
  cat("Class distribution:\n"); print(table(df_fin$label))
  
  final_mod <- svm(
    x = df_fin[-ncol(df_fin)], y = df_fin$label,
    kernel = best_params$kernel, cost = best_params$cost,
    probability = TRUE
  )
  
  # Predictions on original to keep original IDs
  orig_pcs   <- as.data.frame(predict(pca_fin, X_all)[, 1:ncf, drop = FALSE])
  orig_pr    <- predict(final_mod, orig_pcs, probability = TRUE)
  orig_probs <- attr(orig_pr, "probabilities")[, pos_lab]
  
  train_preds <- data.frame(
    ID    = df$ID,
    True  = df$label,
    Pred  = orig_pr,
    Prob2 = orig_probs
  )
  write.csv(train_preds,
            file = file.path(output_dir, paste0("Predictions_", run_id, "_train.csv")),
            row.names = FALSE)
  
  # Evaluation on SMOTE
  tr_pr_smp    <- predict(final_mod, df_fin[-ncol(df_fin)], probability = TRUE)
  tr_probs_smp <- attr(tr_pr_smp, "probabilities")[, pos_lab]  # <<< FIX
  
  cm_tr_smp <- confusionMatrix(tr_pr_smp, df_fin$label, positive = pos_lab)  # <<< FIX
  print(cm_tr_smp)
  
  roc_tr_smp <- roc(df_fin$label, tr_probs_smp, levels = c("1","2"),
                    direction = "<", quiet = TRUE)
  cat(sprintf("Training AUC (SMOTE): %.4f\n", as.numeric(auc(roc_tr_smp))))
  
  # Save parameters, PCA and model
  saveRDS(list(mean = mean_all, sd = sd_all), file.path(output_dir, "std_params_train.rds"))
  saveRDS(pca_fin,      file.path(output_dir, "pca_final.rds"))
  saveRDS(final_mod,    file.path(output_dir, "model_SVM_FINAL.rds"))
  saveRDS(best_params,  file.path(output_dir, paste0("best_params_", run_id, ".rds")))
  saveRDS(ncf,          file.path(output_dir, "n_pca_used.rds"))  # handy for test alignment
  
  # Permutation test on TRAIN (SMOTE diagnostic)
  perm_train <- permutation_auc_test(df_fin$label, tr_probs_smp, n_permutations = 1000, seed = 42)
  cat(paste("Permutation p-value on training =", round(perm_train$p, 4), "\n"))
  ggsave(file.path(output_dir, paste0("AUC_Permutation_", run_id, "_train.png")),
         plot = perm_train$plot, width = 8, height = 6, bg = "white")
  
  # ____________________________________________________
  # ROI permutation importance on TRAINING (ROI-level)
  cat("ROI permutation importance on TRAINING:\n")
  
  base_scores <- attr(predict(final_mod, orig_pcs, probability = TRUE),
                      "probabilities")[, pos_lab]
  y_train <- df$label
  
  pred_base_cls <- factor(ifelse(base_scores >= 0.5, pos_lab, "1"), levels = c("1","2"))
  cm_base  <- caret::confusionMatrix(pred_base_cls, y_train, positive = pos_lab)
  bac_base <- mean(c(cm_base$byClass["Sensitivity"], cm_base$byClass["Specificity"]))
  
  roc_base <- pROC::roc(y_train, base_scores, levels = c("1","2"),
                        direction = "<", quiet = TRUE)
  auc_base <- as.numeric(pROC::auc(roc_base))
  
  perm_importance_roi <- function(X_all_z, y, pca_obj, n_comp, model,
                                  n_reps = 100, pos_label = "2",
                                  auc_base, bac_base) {
    res <- data.frame(ROI = colnames(X_all_z), dAUC = NA_real_, dBAC = NA_real_)
    for (j in seq_along(colnames(X_all_z))) {
      roi <- colnames(X_all_z)[j]
      auc_drop <- numeric(n_reps)
      bac_drop <- numeric(n_reps)
      
      for (r in seq_len(n_reps)) {
        Xp <- X_all_z
        Xp[[roi]] <- sample(Xp[[roi]])
        pcsp <- as.data.frame(predict(pca_obj, Xp)[, 1:n_comp, drop = FALSE])
        pr   <- predict(model, pcsp, probability = TRUE)
        prb  <- attr(pr, "probabilities")[, pos_label]
        
        roc_p <- pROC::roc(y, prb, levels = c("1","2"),
                           direction = "<", quiet = TRUE)
        auc_p <- as.numeric(pROC::auc(roc_p))
        
        pred_cls <- factor(ifelse(prb >= 0.5, pos_label, "1"), levels = c("1","2"))
        cm_p  <- caret::confusionMatrix(pred_cls, y, positive = pos_label)
        bac_p <- mean(c(cm_p$byClass["Sensitivity"], cm_p$byClass["Specificity"]))
        
        auc_drop[r] <- auc_base - auc_p
        bac_drop[r] <- bac_base - bac_p
      }
      
      res$dAUC[j] <- mean(auc_drop, na.rm = TRUE)
      res$dBAC[j] <- mean(bac_drop, na.rm = TRUE)
    }
    res
  }
  
  imp_df <- perm_importance_roi(
    X_all, y_train, pca_fin, ncf, final_mod,
    n_reps = 100, pos_label = pos_lab,
    auc_base = auc_base, bac_base = bac_base
  )
  
  S <- sapply(colnames(X_all), function(cn) suppressWarnings(cor(X_all[[cn]], base_scores, use = "pairwise")))
  S[!is.finite(S)] <- 0
  
  roi_names <- colnames(X_all)
  signed_w  <- sign(S) * imp_df$dAUC[match(roi_names, imp_df$ROI)]
  
  out_csv <- file.path(output_dir, paste0("roi_importance_train_", run_id, ".csv"))
  write.csv(
    data.frame(
      ROI = roi_names,
      dAUC = imp_df$dAUC[match(roi_names, imp_df$ROI)],
      dBAC = imp_df$dBAC[match(roi_names, imp_df$ROI)],
      weight_signed = signed_w
    ),
    out_csv, row.names = FALSE
  )
  cat(sprintf("Saved ROI permutation importance CSV → %s\n", out_csv))
  
  out_mat <- file.path(output_dir, paste0("roi_weights_", run_id, ".mat"))
  R.matlab::writeMat(
    out_mat,
    loadings_matrix         = matrix(signed_w, ncol = 1),
    loadings_rownames_clean = roi_names,
    n_pca_value             = 1
  )
  cat(sprintf("Saved signed ROI weights (MAT) → %s\n", out_mat))
  
  invisible(best_params)
}

# ____________________________________________________
# Apply pipeline to test cohort
#
apply_pipeline <- function(mat_path, scaler_path, pca_path, model_path,
                           output_dir, pos_lab = "2") {
  
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  cat("APPLY PIPELINE (Test)\n")
  
  mat <- readMat(mat_path)
  df  <- data.frame(mat$Cog, check.names = FALSE)
  colnames(df) <- unlist(mat$CogNames)
  
  df$AGE   <- as.numeric(mat$Cov[, 1])
  df$SEX   <- as.factor(mat$Cov[, 2])
  df$ID    <- unlist(mat$ID)
  df$label <- as.factor(unlist(mat$LABEL))
  df$label <- factor(df$label, levels = c("1","2"))
  
  stopifnot(identical(levels(df$label), c("1","2")))
  
  # allow passing either dir or file
  if (dir.exists(scaler_path)) scaler_path <- file.path(scaler_path, "std_params_train.rds")
  if (dir.exists(pca_path))    pca_path    <- file.path(pca_path, "pca_final.rds")
  
  feats  <- setdiff(names(df), c("AGE","SEX","ID","label"))
  okCols <- colMeans(!is.na(df[feats])) > 0.4
  feats  <- feats[okCols]
  df     <- df[c("AGE","SEX","ID","label", feats)]
  okRows <- rowMeans(!is.na(df[feats])) > 0.8
  df     <- df[okRows, ]
  
  # regress AGE/SEX out
  for (fn in feats) df[[fn]] <- regress_covariates(df[[fn]], df)
  
  # scale with training params
  std     <- readRDS(scaler_path)
  mean_tr <- std$mean
  sd_tr   <- std$sd
  
  scale_z <- function(x, m, s) { y <- (x - m) / s; y[!is.finite(y)] <- 0; y }
  
  common   <- intersect(feats, names(mean_tr))
  X_scaled <- as.data.frame(
    mapply(scale_z, df[common], mean_tr[common], sd_tr[common], SIMPLIFY = FALSE)
  )
  
  cat(sprintf("DEBUG: nrow(X_scaled) = %d, ncol(X_scaled) = %d\n",
              nrow(X_scaled), ncol(X_scaled)))
  
  pca_tr <- readRDS(pca_path)
  mod    <- readRDS(model_path)
  
  pcs <- predict(pca_tr, newdata = X_scaled)
  cat(sprintf("DEBUG: pcs is a matrix %d x %d\n", nrow(pcs), ncol(pcs)))
  
  # number of features expected by the SVM = number of PCA components used in training
  ncp_mod <- ncol(mod$SV)
  X_pca   <- as.data.frame(pcs[, seq_len(ncp_mod), drop = FALSE])
  cat(sprintf("DEBUG: X_pca has dimensions %d x %d (ncp_mod = %d)\n",
              nrow(X_pca), ncol(X_pca), ncp_mod))
  
  if (ncol(X_pca) != ncp_mod) stop("Error: X_pca does not have the expected number of columns for the model.")
  
  pred  <- predict(mod, X_pca, probability = TRUE)
  probs <- attr(pred, "probabilities")[, pos_lab]   # <<< FIX
  
  out <- data.frame(ID = df$ID, True = df$label, Pred = pred, Prob2 = probs)
  write.csv(out,
            file = file.path(output_dir, paste0("Predictions_", run_id_test, ".csv")),
            row.names = FALSE)
  
  # Make sure factors are aligned
  out$True <- factor(out$True, levels = c("1","2"))
  out$Pred <- factor(out$Pred, levels = c("1","2"))
  
  cm <- confusionMatrix(data = out$Pred, reference = out$True, positive = pos_lab)  # <<< FIX
  print(cm)
  
  roc_o <- roc(out$True, out$Prob2, levels = c("1","2"), direction = "<", quiet = TRUE)
  cat(sprintf("Test AUC: %.4f\n", as.numeric(auc(roc_o))))
  
  perm <- permutation_auc_test(out$True, out$Prob2, n_permutations = 1000, seed = 123)
  print(paste("Permutation p-value =", round(perm$p, 4)))
  
  ggsave(file.path(output_dir, paste0("AUC_Permutation_", run_id_test, ".png")),
         plot = perm$plot, width = 8, height = 6, bg = "white")
  
  out
}

# ____________________________________________________
# RUN PIPELINE
#
training_mat <- file.path("/link/to/your/training/workspace", paste0(run_id, ".mat"))
training_out <- file.path(
  "/link/to/your/training/output/folder",
  gsub("_.*", "", run_id)
)

test_mat <- file.path("/link/to/your/test/workspace", paste0(run_id_test, ".mat"))
test_out <- file.path(
  "/link/to/your/test/output/folder",
  gsub("_.*", "", run_id_test)
)

dir.create(training_out, showWarnings = FALSE, recursive = TRUE)
dir.create(test_out,     showWarnings = FALSE, recursive = TRUE)

best_params <- train_pipeline(
  mat_path   = training_mat,
  output_dir = training_out,
  pos_lab    = "2"
)

results <- apply_pipeline(
  mat_path    = test_mat,
  scaler_path = file.path(training_out, "std_params_train.rds"),
  pca_path    = file.path(training_out, "pca_final.rds"),
  model_path  = file.path(training_out, "model_SVM_FINAL.rds"),
  output_dir  = test_out,
  pos_lab     = "2"
)

# 
# Script by Fulvia Campo - META-CLASSIFIER (SVM, RF and GLM) with KNN IMPUTATION (k=7), CARET and CV METRICS
# to be used after the SVM script
# ------------------------------------------------------------------------

# Libraries
suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(caret)
  library(pROC)
  library(ggplot2)
  if (!requireNamespace("VIM", quietly = TRUE)) install.packages("VIM")
  library(VIM)
})

# Paths
base_dir    <- "/path/to/your/training/directory"
id_file     <- "/path/to/your/ID/list/ID_Train.xlsx" # xlsx file with subject IDs
output_dir  <- file.path(base_dir, "META_classifier")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

test_base_dir <- "/path/to/your/test/directory"
test_id_file  <- "/path/to/your/ID/list/ID_Test.xlsx" # xlsx file with subject IDs

# Features for the meta-classifier obtained with the SVM.R script
modalities <- c(
  Feature1       = "Predictions_Feature1_train.csv",
  Feature2       = "Predictions_Feature2_train.csv",
  Feature3       = "Predictions_Feature3_train.csv",
  Feature4       = "Predictions_Feature4_train.csv",
  Feature5       = "Predictions_Feature5_train.csv"
)

modalities_test <- c(
  Feature1       = "Predictions_Feature1.csv",
  Feature2       = "Predictions_Feature2.csv",
  Feature3       = "Predictions_Feature3.csv",
  Feature4       = "Predictions_Feature4.csv",
  Feature5       = "Predictions_Feature5.csv"
)

# ------------------------------------------------------------------------
# Utilities
get_prob_col <- function(df) {
  p <- grep("^Prob", names(df), value = TRUE)
  if (length(p) == 0) stop("No 'Prob*' column found. Available: ", paste(names(df), collapse = ", "))
  p[1]
}

make_numeric <- function(x) { suppressWarnings(as.numeric(x)) }

map_to_case_control <- function(x) {
  if (is.numeric(x)) {
    out <- ifelse(x == 1, "Control", "Case")
  } else {
    x_up <- toupper(as.character(x))
    out  <- ifelse(x_up %in% c("NC","CONTROL","HC"), "Control", "Case")
  }
  factor(out, levels = c("Case","Control"))
}

ids_train <- readxl::read_excel(id_file) %>%
  transmute(ID = as.character(ID),
            label = map_to_case_control(LABEL))
cat("TRAIN class count:\n"); print(table(ids_train$label))

# ------------------------------------------------------------------------
# 1) Load TRAIN IDs/labels ---
raw_df <- readxl::read_excel(id_file)
stopifnot(all(c("ID","LABEL") %in% names(raw_df)))

cat("TRAIN LABEL table:\n"); print(table(raw_df$LABEL, useNA="ifany"))

base_df <- raw_df %>%
  transmute(
    ID    = as.character(ID),
    label = map_to_case_control(LABEL)
  )

# 2) Full join of probabilities for each modality
for (mod in names(modalities)) {
  fpath  <- file.path(base_dir, modalities[mod])
  df_mod <- read.csv(fpath, stringsAsFactors = FALSE)
  pcol   <- get_prob_col(df_mod)
  
  df_sel <- df_mod %>%
    select(ID, !!sym(pcol)) %>%
    distinct() %>%
    rename(!!mod := !!sym(pcol))
  
  df_sel$ID <- as.character(df_sel$ID)
  df_sel[[mod]] <- make_numeric(df_sel[[mod]])
  
  base_df <- full_join(base_df, df_sel, by = "ID")
}

# After building the individual df_sel for each modality (but before KNN):
# INTERSECTION-ONLY (before KNN) ----
id_lists <- lapply(names(modalities), function(m) {
  read.csv(file.path(base_dir, modalities[m]), stringsAsFactors = FALSE)$ID
})
complete_ids <- Reduce(intersect, id_lists)
cat("ID intersection size:", length(complete_ids), "\n")

# Build a "clean" TRAIN set using only the intersection (no KNN, no imputations)
train_intersection <- base_df %>%
  filter(ID %in% complete_ids) %>%
  select(-ID)           # label + probability columns already numeric

# Train the three meta-learners on the intersection only:
ctrl <- trainControl(method="cv", number=5, classProbs=TRUE,
                     summaryFunction=twoClassSummary, savePredictions="final")

set.seed(42)
svm_i <- train(label ~ ., data=train_intersection, method="svmLinear",
               metric="ROC", trControl=ctrl)
rf_i  <- train(label ~ ., data=train_intersection, method="rf",
               metric="ROC", trControl=ctrl)
glm_i <- train(label ~ ., data=train_intersection, method="glm", family=binomial(),
               metric="ROC", trControl=ctrl)

# Report AUC
auc_svm_i <- pROC::auc(pROC::roc(svm_i$pred$obs, svm_i$pred$Case, levels=c("Control","Case")))
auc_rf_i  <- pROC::auc(pROC::roc(rf_i$pred$obs,  rf_i$pred$Case,  levels=c("Control","Case")))
auc_glm_i <- pROC::auc(pROC::roc(glm_i$pred$obs, glm_i$pred$Case, levels=c("Control","Case")))
cat(sprintf("INTERSECTION AUC — SVM=%.3f | RF=%.3f | GLM=%.3f\n", auc_svm_i, auc_rf_i, auc_glm_i))

# 3) KNN imputation + median fallback
data_num <- base_df %>% select(-ID, -label)

data_num[] <- lapply(data_num, make_numeric)

data_num <- kNN(data_num, k = 7, imp_var = FALSE)

# Use median as fallback for remaining NAs
if (anyNA(data_num)) {
  med <- apply(data_num, 2, median, na.rm = TRUE)
  for (col in names(data_num)) {
    nas <- is.na(data_num[[col]])
    if (any(nas)) data_num[[col]][nas] <- med[col]
  }
}

# 4) Decision matrix ---
decision_matrix <- bind_cols(
  ID    = base_df$ID,
  label = base_df$label,
  data_num
)
stopifnot(sum(is.na(decision_matrix)) == 0)

# Set 'label' with Case as first level for caret/twoClassSummary
decision_matrix$label <- factor(decision_matrix$label, levels = c("Case","Control"))

train_data <- decision_matrix %>% select(-ID)

# 5) Meta-classifier (caret)
set.seed(42)
ctrl <- trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# Linear SVM
svm_fit <- train(
  label ~ ., data = train_data,
  method = "svmLinear",
  metric = "ROC",
  trControl = ctrl
)

# Random Forest
rf_fit <- train(
  label ~ ., data = train_data,
  method = "rf",
  metric = "ROC",
  trControl = ctrl
)

# Logistic Regression
glm_fit <- train(
  label ~ ., data = train_data,
  method = "glm",
  family = "binomial",
  metric = "ROC",
  trControl = ctrl
)

# 6) Confusion matrix + AUC (from CV)
# SVM
svm_preds <- svm_fit$pred %>%
  filter(C == svm_fit$bestTune$C)
cm_svm_cv  <- confusionMatrix(svm_preds$pred, svm_preds$obs, positive = "Case")
auc_svm_cv <- as.numeric(pROC::auc(pROC::roc(svm_preds$obs, svm_preds$Case, levels = c("Control","Case"))))

# RF
rf_preds <- rf_fit$pred %>%
  filter(mtry == rf_fit$bestTune$mtry)
cm_rf_cv  <- confusionMatrix(rf_preds$pred, rf_preds$obs, positive = "Case")
auc_rf_cv <- as.numeric(pROC::auc(pROC::roc(rf_preds$obs, rf_preds$Case, levels = c("Control","Case"))))

# GLM (no tuning)
glm_preds <- glm_fit$pred
cm_glm_cv  <- confusionMatrix(glm_preds$pred, glm_preds$obs, positive = "Case")
auc_glm_cv <- as.numeric(pROC::auc(pROC::roc(glm_preds$obs, glm_preds$Case, levels = c("Control","Case"))))

# 7) Print summary
cat("\n### CV — Confusion Matrices ###\n")
print(cm_svm_cv)
print(cm_rf_cv)
print(cm_glm_cv)

cat(sprintf("\n### CV — AUCs ###\nSVM = %.3f | RF = %.3f | GLM = %.3f\n",
            auc_svm_cv, auc_rf_cv, auc_glm_cv))

# 8) ROC plots (from CV predictions)
plot_roc_from_preds <- function(pred_df, title, file) {
  roc_obj <- pROC::roc(pred_df$obs, pred_df$Case, levels = c("Control","Case"))
  df <- data.frame(FPR = 1 - roc_obj$specificities, TPR = roc_obj$sensitivities)
  g <- ggplot(df, aes(x = FPR, y = TPR)) +
    geom_line(linewidth = 1.2) +
    geom_abline(linetype = "dashed") +
    ggtitle(sprintf("%s (AUC = %.3f)", title, pROC::auc(roc_obj))) +
    theme_minimal()
  ggsave(filename = file.path(output_dir, file), plot = g, width = 6, height = 5)
}

plot_roc_from_preds(svm_preds, "ROC Meta-SVM (CV)", "ROC_Meta_SVM_CV.png")
plot_roc_from_preds(rf_preds,  "ROC Meta-RF (CV)",  "ROC_Meta_RF_CV.png")
plot_roc_from_preds(glm_preds, "ROC Meta-GLM (CV)", "ROC_Meta_GLM_CV.png")

# 9) Model comparison
res <- resamples(list(SVM = svm_fit, RF = rf_fit, GLM = glm_fit))
cat("\n### CV Summary (Accuracy, Kappa, ROC, Sens, Spec) ###\n")
print(summary(res))

cat("\n### Best parameters ###\n")
cat("SVM best C  = ", svm_fit$bestTune$C,   "\n")
cat("RF best mtry = ", rf_fit$bestTune$mtry, "\n")

# 10) Save models and data
saveRDS(svm_fit,    file = file.path(output_dir, "META_SVM_FINAL.rds"))
saveRDS(rf_fit,     file = file.path(output_dir, "META_RF_FINAL.rds"))
saveRDS(glm_fit,    file = file.path(output_dir, "META_GLM_FINAL.rds"))
saveRDS(train_data, file = file.path(output_dir, "META_input_matrix.rds"))

# 11) External TEST
raw_test <- readxl::read_excel(test_id_file)
stopifnot(all(c("ID","LABEL") %in% names(raw_test)))

cat("TEST LABEL table:\n"); print(table(raw_test$LABEL, useNA="ifany"))

test_df <- raw_test %>%
  transmute(
    ID    = as.character(ID),
    label = map_to_case_control(LABEL)           # same robust mapping
  )

# Join TEST prob columns
for (mod in names(modalities_test)) {
  fpath  <- file.path(test_base_dir, modalities_test[mod])
  df_mod <- read.csv(fpath, stringsAsFactors = FALSE)
  pcol   <- get_prob_col(df_mod)
  
  df_sel <- df_mod %>%
    select(ID, !!sym(pcol)) %>%
    distinct() %>%
    rename(!!mod := !!sym(pcol))
  
  df_sel$ID <- as.character(df_sel$ID)
  df_sel[[mod]] <- make_numeric(df_sel[[mod]])
  
  test_df <- full_join(test_df, df_sel, by = "ID")
}

# Align predictors as in TRAIN
predictors <- setdiff(colnames(train_data), "label")

# Add missing columns as NA if needed
missing_cols <- setdiff(predictors, colnames(test_df))
if (length(missing_cols)) for (cc in missing_cols) test_df[[cc]] <- NA_real_

# Order columns
test_mat <- test_df %>% select(ID, label, all_of(predictors))

# TEST imputation using TRAIN medians (post-imputation)
train_medians <- apply(train_data[, predictors, drop = FALSE], 2, median, na.rm = TRUE)
for (cc in predictors) {
  nas <- is.na(test_mat[[cc]])
  if (any(nas)) test_mat[[cc]][nas] <- train_medians[[cc]]
}
stopifnot(sum(is.na(test_mat[, predictors])) == 0)

X_test <- test_mat %>% select(all_of(predictors))
y_test <- factor(test_mat$label, levels = c("Case","Control"))

# TEST predictions
# SVM
svm_prob <- predict(svm_fit, X_test, type = "prob")[, "Case"]
svm_roc  <- pROC::roc(y_test, svm_prob, levels = c("Control","Case"))
svm_auc  <- as.numeric(pROC::auc(svm_roc))
svm_pred <- factor(ifelse(svm_prob >= 0.5, "Case", "Control"), levels = c("Case","Control"))
cm_svm_t <- caret::confusionMatrix(svm_pred, y_test, positive = "Case")

# RF
rf_prob <- predict(rf_fit, X_test, type = "prob")[, "Case"]
rf_roc  <- pROC::roc(y_test, rf_prob, levels = c("Control","Case"))
rf_auc  <- as.numeric(pROC::auc(rf_roc))
rf_pred <- factor(ifelse(rf_prob >= 0.5, "Case", "Control"), levels = c("Case","Control"))
cm_rf_t <- caret::confusionMatrix(rf_pred, y_test, positive = "Case")

# GLM
glm_prob <- predict(glm_fit, X_test, type = "prob")[, "Case"]
glm_roc  <- pROC::roc(y_test, glm_prob, levels = c("Control","Case"))
glm_auc  <- as.numeric(pROC::auc(glm_roc))
glm_pred <- factor(ifelse(glm_prob >= 0.5, "Case", "Control"), levels = c("Case","Control"))
cm_glm_t <- caret::confusionMatrix(glm_pred, y_test, positive = "Case")

cat("\n### EXTERNAL TEST — Confusion Matrices ###\n")
print(cm_svm_t); print(cm_rf_t); print(cm_glm_t)
cat(sprintf("\n### EXTERNAL TEST — AUCs ###\nSVM = %.3f | RF = %.3f | GLM = %.3f\n",
            svm_auc, rf_auc, glm_auc))

# 12) Save TEST ROC curves
plot_save <- function(roc_obj, title, file) {
  df <- data.frame(FPR = 1 - roc_obj$specificities, TPR = roc_obj$sensitivities)
  g  <- ggplot(df, aes(FPR, TPR)) +
    geom_line(linewidth = 1.2) +
    geom_abline(linetype = "dashed") +
    ggtitle(sprintf("%s (AUC = %.3f)", title, pROC::auc(roc_obj))) +
    theme_minimal()
  ggsave(filename = file.path(output_dir, file), plot = g, width = 6, height = 5)
}
plot_save(svm_roc, "ROC Meta-SVM — TEST", "ROC_Meta_SVM_TEST.png")
plot_save(rf_roc,  "ROC Meta-RF — TEST",  "ROC_Meta_RF_TEST.png")
plot_save(glm_roc, "ROC Meta-GLM — TEST", "ROC_Meta_GLM_TEST.png")

# 13) Export TEST probabilities
out_probs <- data.frame(
  ID        = test_mat$ID,
  label     = y_test,
  SVM_Prob  = svm_prob,
  RF_Prob   = rf_prob,
  GLM_Prob  = glm_prob
)
write.csv(out_probs, file.path(output_dir, "META_TEST_probabilities.csv"), row.names = FALSE)

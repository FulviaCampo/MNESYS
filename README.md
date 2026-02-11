# scz-bd-multimodal-classification
# Cross-diagnostic neurobiological signatures of psychosis and mood disorders identified via multimodal Machine Learning

This repository contains a suite of **R scripts** designed for the analysis of multimodal neuroimaging and cognitive data in psychiatric disorders (Schizophrenia [SCZ] and Bipolar Disorder [BD]). 

The pipeline covers Unimodal Classification (SVM/RF), Multimodal Integration (Meta-Classifier), Generalizability testing via Leave-One-Site-Out (LOSO) Cross-Validation, and Transdiagnostic Risk Scoring.

**Author:** Fulvia Campo

---

## 📋 Table of Contents
1. [Prerequisites](#prerequisites)
2. [Data Structure](#data-structure)
3. [Pipeline Workflow](#pipeline-workflow)
    - [Phase 1: Unimodal & Meta-Classification](#phase-1-unimodal--meta-classification)
    - [Phase 2: Generalizability (LOSO)](#phase-2-generalizability-loso-stacking)
    - [Phase 3: Continuous Risk Scoring](#phase-3-continuous-risk-scoring)

---

## Prerequisites

The scripts require **R (>= 4.0)** and the following packages. You can install them using:

```r
install.packages(c(
  "R.matlab", "caret", "e1071", "pROC", "ggplot2", 
  "dplyr", "readxl", "VIM", "DMwR", "randomForest", 
  "ranger", "glmnet", "tibble", "readr", "stringr", 
  "tidyr", "mvtnorm", "mclust"
))
```

> **Intended order of execution**
- `SVM.R` → `SCZ-BD_Meta-Classifier.R`
- `LOSOCV.R` → `Greedy_Stacking_LOSO.R`
- `RiskScore.R` (last; standalone)

## Data Structure

### 1. Neuroimaging & Cognitive Data (`.mat` format)
The primary input for `SVM.R`, `LOSOCV.R`, and `RiskScore.R` are MATLAB files. Each `.mat` file should contain a structure or separate variables with the following fields:

| Field Name | Description | Format |
| :--- | :--- | :--- |
| **`Cog`** (or `DATA`/`X`) | The feature matrix (e.g., Volumetric features, BOLD signal, connectivity matrices...). | Matrix ($N_{subjects} \times P_{features}$) |
| **`Cov`** | Covariates for regression (Age, Sex, TIV). | Matrix ($N \times K$) |
| **`LABEL`** | Diagnostic labels. | Vector ($N \times 1$). **1 = NC (Control), 2 = Patient** |
| **`ID`** | Subject identifiers. | Cell Array/String Vector ($N \times 1$) |
| **`CogNames`** | Names of the features (ROIs). | Cell Array of strings |
| **`CovNames`** | Names of the covariates (e.g., `{'AGE', 'SEX', 'TIV'}`). | Cell Array of strings |

> **Note:** For the `Cov` matrix, the scripts typically expect **Column 1 = Age** and **Column 2 = Sex** (1/2 or 0/1). Ensure consistency across cohorts.

### 2. Subject Lists (`.xlsx` format)
For the **Meta-Classifier** (`SCZ-BD_Meta-Classifier.R`), you need Excel files defining the training and testing cohorts:

* **File:** `ID_Train.xlsx` / `ID_Test.xlsx`
* **Columns:**
    * `ID`: Subject Identifier (must match the .mat files).
    * `LABEL`: Diagnostic label (accepted: `1`/`2` or `NC`/`SCZ`/`BD`).

### 3. Recommended Directory Hierarchy
To keep the pipeline organized and ensure scripts find the necessary dependencies, we recommend the following folder structure:

```text
Project_Root/
├── Data/
│   ├── Cohort1/
│   │   ├── Cohort1_Volume.mat
│   │   └── Cohort1_Cortical.mat
│   ├── Cohort2/
│   │   ├── Cohort2_Volume.mat
│   │   └── Cohort2_Cortical.mat
│   └── ID_Lists/
│       ├── ID_Train.xlsx
│       └── ID_Test.xlsx
├── Unimodal_Results/
│   ├── SVM_Volume/
│   │   └── Predictions_Cohort1_train.csv
│   └── SVM_Cortical/
│       └── Predictions_Cohort1_train.csv
├── LOSO_Results/
│   └── Unimodal_Predictions/   <-- Input for Greedy Stacking
│       ├── Feature1_predictions_test_COHORT1.csv
│       ├── Feature1_predictions_test_COHORT2.csv
│       └── ...
└── Output/
    ├── Meta_Classifier/
    ├── Greedy_Stacking/
    └── Risk_Scores/
```

## Pipeline Workflow

The analysis is structured into three main phases, each addressing a specific clinical or methodological question. The scripts are designed to be run sequentially to ensure data dependencies are met.

```mermaid
graph TD
    Data[Multimodal Data] --> Phase1
    Data --> Phase2
    Data --> Phase3

    subgraph Phase1 [Phase 1: Cross-Diagnostic Generalizability]
        Direction1[Train: SCZ vs NC <br/> Test: BD vs NC]
        SVM[Unimodal SVM] --> Meta[Meta-Classifier]
    end

    subgraph Phase2 [Phase 2: Cross-Site Replicability]
        Direction2[Train: Sites A+B <br/> Test: Site C]
        LOSO[Unimodal LOSO] --> Greedy[Greedy Stacking]
    end

    subgraph Phase3 [Phase 3: Transdiagnostic Scoring]
        Norm[Normative Modeling <br/> Train: NC only]
        Risk[Continuous Risk Score]
    end
```

### Phase 1: Unimodal & Meta-Classification
This phase establishes the baseline performance using standard Train/Test validation. First, models are trained on individual modalities (Unimodal), and then their predictions are aggregated to train a Meta-Classifier. We used it to train on SCZ-NC, and test on BD-NC, and viceversa.

#### 1. Unimodal Classification (`SVM.R`)
Trains a Support Vector Machine (SVM) on a single data modality (e.g., Gray Matter Volume, BOLD features).
* **Method:** Nested Cross-Validation for hyperparameter tuning (PCA components, SVM Cost/Kernel).
* **Preprocessing:** Covariate regression (Age, Sex), Z-scoring, and **SMOTE** (Synthetic Minority Over-sampling Technique) to balance classes in the training folds.
* **Interpretation:** Calculates ROI Permutation Importance and saves signed weights for brain mapping.
* **Output:** Generates probability predictions (`Predictions_RunID_train.csv`) required for the next step.

#### 2. Multimodal Integration (`SCZ-BD_Meta-Classifier.R`)
Aggregates the probability scores from multiple `SVM.R` runs to train a robust meta-learner.
* **Input:** The CSV prediction files generated in Step 1.
* **Method:** Stacking Ensemble. It trains three meta-learners: Linear SVM, Random Forest, and GLM.
* **Features:**
    * Uses **KNN imputation (k=7)** to handle missing modalities for specific subjects.
    * Evaluates performance on an external Test set.

---
### Phase 2: Generalizability (LOSO Stacking)
This phase tests the robustness of the models across different sites using Leave-One-Site-Out (LOSO) Cross-Validation, only for the SCZ-NC cohort.

#### 3. Unimodal LOSO (`LOSOCV.R`)
Runs the base unimodal models iterating through sites: trains on $N-1$ sites and tests on the remaining site.
* **Method:** Random Forest (using `ranger` or `randomForest`) with inner CV for hyperparameter tuning.
* **Features:**
    * Site-wise imputation for missing values.
    * Harmonization/Residualization of covariates (Age, Sex, TIV).
    * Exports **ROI Importance** and signed weights for visualization.
* **Output:** Generates `predictions_test_SiteName.csv` for every site.

#### 4. Greedy Stacking (`Greedy_Stacking_LOSO.R`)
Optimizes the combination of the unimodal LOSO predictions generated in Step 3.
* **Input:** A folder containing the unimodal predictions from `LOSOCV.R`.
* **Method:** **Greedy Forward Selection**. It iteratively adds modalities that improve the AUC/BAC score.
* **Meta-Learner:** Elastic-Net Logistic Regression with Bagging.
* **Output:** Identifies the "Best Subset" of modalities and provides the final stacked performance metrics.

---
### Phase 3: Continuous Risk Scoring
This phase moves beyond binary classification to assign a continuous "probability of disease" score, useful for transdiagnostic analysis.

#### 5. Transdiagnostic Risk Score (`RiskScore.R`)
Calculates a risk score based on **Normative Modeling**, trained exclusively on Healthy Controls (NC).
* **Concept:** Trains a model to learn the "Healthy" distribution. Deviations from this distribution are interpreted as disease risk.
* **Algorithms:**
    * **Mahalanobis Distance**.
    * **One-Class SVM (OCSVM)**.
    * **Gaussian Mixture Models (GMM)**.
* **Features:** Includes bootstrap analysis for group differences and percentile-based thresholding.
* **Output:** A CSV file with risk scores for each subject and distribution plots (Violin/Boxplots).


## Usage Notes

### 1. Configuration
Each script contains a **Config** section at the very top. Before running any analysis, you **must** open the scripts and update the following paths to match your local environment:

* **`base_dir` / `output_dir`**: The root folders for inputs and outputs.
* **`.mat` file paths**: Point these to your specific neuroimaging/cognitive data files.
* **`.xlsx` file paths**: For the Meta-Classifier, ensure `id_file` points to your subject lists.

### 2. Running the Phase 1 Pipeline (Unimodal + Meta)
To successfully train the Meta-Classifier, follow this strict sequence:

1.  **Run `SVM.R` multiple times**: Execute the script for *each* modality you wish to include (e.g., once for Volume, once for Cortical Thickness, etc.).
    * *Tip:* Rename the output CSVs clearly (e.g., `Predictions_Volume_train.csv`, `Predictions_Cortical_train.csv`).
2.  **Update `SCZ-BD_Meta-Classifier.R`**:
    * Locate the `modalities` and `modalities_test` lists in the script.
    * Update the filenames to match the CSVs generated in step 1.
    * **Example:**
        ```r
        modalities <- c(
          Volume   = "Predictions_Volume_train.csv",
          Cortical = "Predictions_Cortical_train.csv"
        )
        ```
3.  **Run `SCZ-BD_Meta-Classifier.R`**: This will now load the aligned predictions and train the stacked models.

### 3. Running the Phase 2 Pipeline (LOSO)
1.  **Run `LOSOCV.R`**:
    * Define your sites in the `datasets` list (e.g., `COHORT1`, `COHORT2`).
    * This script will output one CSV file per site (e.g., `predictions_test_COHORT1.csv`).
2.  **Run `Greedy_Stacking_LOSO.R`**:
    * Ensure `base_dir` points to the folder containing the LOSO CSV results.
    * Update the `feature_names` vector to match the column names in your CSVs (usually the modality names).

### 4. Running Phase 3 (Risk Score)
* **Consistency is key**: In `RiskScore.R`, ensure that `train_mat_paths`, `test_mat_paths`, and `block_tags` have the **same length** and **same order**.
    * *Correct:* Path to Volume, Path to FaceTask -> Tag "Volume", Tag "FaceTask".
    * *Incorrect:* Path to Volume, Path to FaceTask -> Tag "FaceTask", Tag "Volume".

# Multi-Class Image Classification with Random Forest and SVM

An end-to-end machine learning project implementing classical image classification on a 5-category image dataset (`dalmatian`, `dollar_bill`, `pizza`, `soccer_ball`, and `sunflower`) using a tuned `RandomForestClassifier` and comparing its performance against a Support Vector Machine (`SVC`).

---

## Project Overview

This project demonstrates how tabular machine learning estimators handle raw image classification without deep convolutional layers. Using 308 JPEG images from `images.zip`, the workflow builds a standardized pixel-flattening preprocessing pipeline, optimizes hyperparameters via 5-fold cross-validation (`GridSearchCV`), evaluates generalization on a held-out test set, inspects pixel-level feature importances, and provides single-image inference.

### Key Results Summary
* **Dataset:** 308 images across 5 classes (`sunflower`: 85, `dalmatian`: 67, `soccer_ball`: 53, `pizza`: 52, `dollar_bill`: 51)
* **Input Representation:** `64×64` RGB images normalized to `[0.0, 1.0]` and flattened into `12,288` features (`80/20` stratified split: 246 train / 62 test)
* **Tuned Random Forest (`GridSearchCV`):**
  * Best Parameters: `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`
  * 5-Fold Cross-Validation Weighted F1: **0.7696**
  * Test Accuracy: **0.7419** (`46/62` correct)
* **Bonus Comparison — Tuned SVM (`StandardScaler` + `SVC`):**
  * Test Accuracy / Weighted F1: **~0.807** (`50/62` correct), outperforming Random Forest on high-dimensional scaled pixel features.

---

## Repository Structure

```text
├── image_classification_rf.ipynb   # Complete Google Colab notebook (Tasks 1–6)
├── images.zip                      # Source dataset archive (5 categories, 308 images)
├── rf_confusion_matrix.png         # Random Forest test-set confusion matrix
├── rf_feature_importances.png      # Top-20 pixel coordinates by Gini importance
├── model_comparison.png            # Side-by-side Random Forest vs. SVM metrics chart
├── image_classification_report.pdf # Concise 2-page technical report with visuals
└── README.md                       # Project documentation and setup guide
```

---

## How to Run the Notebook

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File > Open notebook > GitHub** and paste this repository's URL (or upload `image_classification_rf.ipynb` directly).
3. Run the cells sequentially (**Runtime > Run all**).
4. When prompted in **Task 1**, upload `images.zip` (or mount your Google Drive if `images.zip` is stored there).

### Option 2: Local Python Environment
1. Clone the repository and navigate into the project directory:
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```
2. Install the required dependencies:
   ```bash
   pip install numpy pillow scikit-learn matplotlib jupyter
   ```
3. Ensure `images.zip` is in the root directory, then launch Jupyter:
   ```bash
   jupyter notebook image_classification_rf.ipynb
   ```

---

## Notebook Workflow Breakdown

1. **Task 1 — Dataset Selection & Preprocessing:** Extracts `images.zip`, converts images to `RGB`, resizes uniformly to `64×64`, scales pixel intensities to `[0, 1]`, flattens to 1D vectors (`12,288` features), and performs a stratified `80/20` train-test split.
2. **Task 2 — Random Forest Training:** Uses `GridSearchCV` (5-fold CV, `scoring="f1_weighted"`) across `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf` to select `best_estimator_`.
3. **Task 3 — Model Evaluation:** Computes test-set Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, a classification report, and plots the confusion matrix (`rf_confusion_matrix.png`).
4. **Task 4 — Feature Importance Visualization:** Extracts `feature_importances_` and maps the top 20 flattened indices back to `(Channel, Row, Col)` coordinates (`rf_feature_importances.png`).
5. **Task 5 — Single-Image Inference:** Defines `predict_new_image()` to apply identical training preprocessing to unseen images and output predicted labels with class-vote probabilities.
6. **Task 6 — Bonus SVM Comparison:** Trains a `StandardScaler` + `SVC` pipeline via `GridSearchCV` and compares test metrics against Random Forest (`model_comparison.png`).

---

## Deployment Considerations

To deploy this classifier in production:
* **Prevent Train-Serve Skew:** Package the exact `preprocess_image()` transformation (`RGB` conversion, `64×64` bilinear resize, `[0, 1]` scaling, flattening) alongside the serialized `joblib` model artifact and class label mapping.
* **Future Improvements:** Because flattened raw pixels lack spatial invariance to rotation, scale, and translation, future iterations can incorporate engineered descriptors (e.g., HOG, color histograms) or transfer learning with a pretrained Convolutional Neural Network (CNN).
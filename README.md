# Breast Cancer Classification Using Random Forest

An end-to-end clinical machine learning pipeline and interactive web application for diagnosing breast tumors as **Benign** or **Malignant** using cellular morphometric biopsy features from the Wisconsin Breast Cancer Diagnostic dataset (`sklearn.datasets.load_breast_cancer`).

---

## Key Highlights

- **Diagnostic Classification Pipeline**: Automated binary classification system with explicit clinical class mapping (`1 = Malignant`, `0 = Benign`) so probability scores directly represent malignancy risk.
- **Feature Selection & Dimensionality Reduction**:
  - **Exploratory Correlation Analysis**: Isolates multi-collinear cellular morphometric measurements (radius, perimeter, area, concavity, concave points) strictly on the training split to prevent data leakage.
  - **Pearson Correlation Filtering (`|r| > 0.90`)**: Removes 10 redundant collinear features, reducing 30 raw features to 20.
  - **Recursive Feature Elimination (RFE)**: Surfaces the top **10** most discriminative biomarkers using a Random Forest estimator.
- **Ensemble Modeling & Hyperparameter Optimization**:
  - Trains a bagged `RandomForestClassifier` (`bootstrap=True`) tuned via **5-Fold Stratified Cross-Validation** and `GridSearchCV` across `n_estimators`, `max_depth`, `min_samples_split`, and `max_features`.
- **Clinical Metric Optimization & Interpretability**:
  - Sweeps out-of-fold validation probabilities to optimize the **F2-score** (weighting Recall higher than Precision) and lower the decision threshold from `0.50` to **`0.41`**, increasing malignant sensitivity and reducing critical false negatives.
  - Evaluates model reliability with **Sensitivity (Recall)**, **Specificity**, **Precision**, **F1-Score**, **F2-Score**, **ROC-AUC**, **PR-AUC**, and **Gini Feature Importance**.
- **Interactive Clinical Web App**:
  - Built with **Flask** + responsive dark-mode **HTML/CSS/JS** dashboard featuring live biomarker sliders, real held-out test presets, an interactive threshold cutoff slider, and diagnostic visualizations.

---

## Model Performance (Held-Out Test Set, $n = 114$)

| Metric | Default Threshold (`0.50`) | Tuned Clinical Threshold (`0.41`) |
| :--- | :---: | :---: |
| **Sensitivity (Malignant Recall)** | 88.10% | **90.48%** |
| **Specificity** | 98.61% | **98.61%** |
| **Precision (PPV)** | 97.37% | **97.44%** |
| **F1-Score** | 0.9250 | **0.9383** |
| **F2-Score (Clinical Target)** | 0.8981 | **0.9179** |
| **ROC-AUC** | 0.9907 | **0.9907** |
| **PR-AUC (Average Precision)** | 0.9856 | **0.9856** |
| **False Negatives (Missed Malignant)** | 5 | **4** |

### Best Cross-Validated Hyperparameters
- **CV Best ROC-AUC**: `0.9897` (5-Fold Stratified CV)
- `n_estimators`: `200`
- `max_depth`: `None`
- `min_samples_split`: `5`
- `max_features`: `"sqrt"`
- `bootstrap`: `True`

---

## Top RFE-Selected Biomarkers (Gini Importance)

| Rank | Biomarker | Gini Importance |
| :---: | :--- | :---: |
| 1 | `mean radius` | 0.2865 |
| 2 | `mean concavity` | 0.2256 |
| 3 | `worst concavity` | 0.1516 |
| 4 | `radius error` | 0.0839 |
| 5 | `worst compactness` | 0.0643 |
| 6 | `mean compactness` | 0.0502 |
| 7 | `mean texture` | 0.0383 |
| 8 | `concavity error` | 0.0345 |
| 9 | `worst smoothness` | 0.0336 |
| 10 | `mean smoothness` | 0.0315 |

---

## Diagnostic Visualizations

| Pearson Correlation Matrix | Gini Biomarker Importance |
| :---: | :---: |
| ![Correlation Heatmap](static/plots/correlation_heatmap.png) | ![Gini Importance](static/plots/gini_importance.png) |

| ROC & Precision-Recall Curves | Clinical Threshold Optimization |
| :---: | :---: |
| ![ROC and PR Curves](static/plots/roc_pr_curves.png) | ![Threshold Optimization](static/plots/threshold_optimization.png) |

---

## Project Structure

```text
Breast-Cancer-Classifier/
├── app.py                     # Flask web server & REST API (/api/predict, /api/metrics, /api/samples)
├── train_pipeline.py          # End-to-end ML training, feature selection, tuning & plotting
├── requirements.txt           # Python dependencies
├── artifacts/
│   ├── model_bundle.joblib    # Serialized Random Forest model, stats, samples & summary
│   └── metrics_summary.json   # Human-readable evaluation & feature selection report
├── static/
│   ├── css/style.css          # Clinical dashboard styling
│   ├── js/app.js              # Interactive sliders, presets & API integration
│   └── plots/                 # Generated diagnostic charts (PNG)
└── templates/
    └── index.html             # Multi-tab diagnostic web interface
```

---

## Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/salarraza28-sys/Breast-Cancer-Classifier.git
cd Breast-Cancer-Classifier
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Training Pipeline (Optional — Pre-trained Artifacts Included)
```bash
python train_pipeline.py
```

### 4. Launch the Web Application
```bash
python app.py
```
Open your browser at `http://127.0.0.1:5000`.

---

## REST API Endpoints

- `GET /api/metrics` — Returns dataset metadata, correlation-filtered features, RFE rankings, hyperparameters, and evaluation metrics.
- `GET /api/samples` — Returns real held-out Benign and Malignant test-set feature profiles.
- `POST /api/predict` — Classifies a biopsy sample given the 10 selected biomarkers and an optional `threshold`:
  ```json
  {
    "threshold": 0.41,
    "features": {
      "mean radius": 17.99,
      "mean texture": 10.38,
      "mean smoothness": 0.1184,
      "mean compactness": 0.2776,
      "mean concavity": 0.3001,
      "radius error": 1.095,
      "concavity error": 0.05373,
      "worst smoothness": 0.1622,
      "worst compactness": 0.6656,
      "worst concavity": 0.7119
    }
  }
  ```

---

## Disclaimer
This application is intended strictly for educational, research, and demonstration purposes and is not a certified medical device or substitute for clinical pathology review.

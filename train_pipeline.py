"""
Breast Cancer Classification Pipeline using Random Forest.

Implements:
1. Automated data loading (Wisconsin Breast Cancer Diagnostic dataset).
2. Exploratory correlation analysis & Pearson correlation filtering (|r| > 0.90).
3. Recursive Feature Elimination (RFE) for biomarker selection.
4. Bagged Random Forest hyperparameter tuning via Stratified K-Fold GridSearchCV.
5. Clinical threshold optimization (F2-score / sensitivity maximization) to minimize false negatives.
6. Evaluation (Recall, ROC-AUC, PR-AUC, F1, Confusion Matrix) & Gini feature importance plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = BASE_DIR / "static" / "plots"

CORRELATION_THRESHOLD = 0.90
RFE_N_FEATURES = 10
RANDOM_STATE = 42


def configure_plot_style() -> None:
    """Configure consistent, clean clinical styling for generated plots."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "grid.alpha": 0.5,
            "font.size": 10,
        }
    )


def pearson_correlation_filter(
    df_train: pd.DataFrame, threshold: float = CORRELATION_THRESHOLD
) -> tuple[list[str], list[dict[str, Any]], pd.DataFrame]:
    """
    Identify and remove highly collinear features using Pearson |r| > threshold
    computed strictly on the training set.
    """
    corr_matrix = df_train.corr(method="pearson").abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    dropped_details: list[dict[str, Any]] = []
    to_drop: set[str] = set()

    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        if high_corr:
            to_drop.add(col)
            top_match = max(high_corr, key=lambda r: upper.loc[r, col])
            dropped_details.append(
                {
                    "dropped_feature": col,
                    "correlated_with": top_match,
                    "pearson_r": round(float(upper.loc[top_match, col]), 4),
                }
            )

    kept_features = [c for c in df_train.columns if c not in to_drop]
    return kept_features, dropped_details, corr_matrix


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute clinical binary classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "recall_sensitivity": round(float(recall_score(y_true, y_pred)), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def optimize_clinical_threshold(
    y_train: np.ndarray, oof_probs: np.ndarray
) -> tuple[float, pd.DataFrame]:
    """
    Sweep classification thresholds on out-of-fold training probabilities to
    maximize F2-score (prioritizing malignant sensitivity / minimizing false negatives).
    """
    thresholds = np.arange(0.10, 0.86, 0.01)
    records = []
    for t in thresholds:
        y_pred = (oof_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, y_pred).ravel()
        sens = recall_score(y_train, y_pred)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = precision_score(y_train, y_pred, zero_division=0)
        f1 = f1_score(y_train, y_pred, zero_division=0)
        f2 = fbeta_score(y_train, y_pred, beta=2, zero_division=0)
        records.append(
            {
                "threshold": round(float(t), 2),
                "sensitivity": sens,
                "specificity": spec,
                "precision": prec,
                "f1": f1,
                "f2": f2,
                "fn": int(fn),
            }
        )

    sweep_df = pd.DataFrame(records)
    best_row = sweep_df.sort_values(
        by=["f2", "sensitivity", "specificity"], ascending=[False, False, False]
    ).iloc[0]
    return float(best_row["threshold"]), sweep_df


def save_correlation_heatmap(corr_matrix: pd.DataFrame, out_path: Path) -> None:
    """Plot Pearson correlation heatmap of the 30 cellular morphometric features."""
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="mako",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.3,
        linecolor="#0f172a",
        cbar_kws={"shrink": 0.75, "label": "|Pearson r|"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Matrix (Morphometric Features - Training Set)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(fontsize=7, rotation=60, ha="right")
    plt.yticks(fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_gini_importance_plot(
    features: list[str], importances: np.ndarray, out_path: Path
) -> None:
    """Plot Gini feature importance for the RFE-selected biomarkers."""
    order = np.argsort(importances)
    sorted_feats = [features[i] for i in order]
    sorted_imps = importances[order]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.viridis(np.linspace(0.35, 0.9, len(sorted_feats)))
    bars = ax.barh(sorted_feats, sorted_imps, color=colors, edgecolor="#0f172a")
    for bar, val in zip(bars, sorted_imps):
        ax.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
            color="#e2e8f0",
        )
    ax.set_xlim(0, max(sorted_imps) * 1.18)
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
    ax.set_title("Random Forest Biomarker Importance (RFE-Selected Features)", fontweight="bold")
    ax.grid(axis="x", linestyle="--")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_roc_pr_curves(
    y_test: np.ndarray, y_prob: np.ndarray, out_path: Path
) -> None:
    """Plot ROC Curve and Precision-Recall Curve side by side."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    ax1.plot(fpr, tpr, color="#38bdf8", lw=2.4, label=f"Random Forest (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1.2, label="Random Baseline")
    ax1.fill_between(fpr, tpr, alpha=0.15, color="#38bdf8")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax1.set_title("ROC Curve (Held-Out Test Set)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax1.grid(True, linestyle="--")

    ax2.plot(recall, precision, color="#34d399", lw=2.4, label=f"PR-AUC = {pr_auc:.4f}")
    ax2.fill_between(recall, precision, alpha=0.15, color="#34d399")
    ax2.set_xlabel("Recall (Malignant Sensitivity)")
    ax2.set_ylabel("Precision (Positive Predictive Value)")
    ax2.set_title("Precision-Recall Curve (Held-Out Test Set)", fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax2.grid(True, linestyle="--")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_threshold_plot(
    sweep_df: pd.DataFrame, optimal_threshold: float, out_path: Path
) -> None:
    """Plot clinical metrics across decision thresholds."""
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(sweep_df["threshold"], sweep_df["sensitivity"], label="Sensitivity (Recall)", color="#f43f5e", lw=2.2)
    ax.plot(sweep_df["threshold"], sweep_df["specificity"], label="Specificity", color="#38bdf8", lw=2.0)
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1-Score", color="#a78bfa", lw=2.0)
    ax.plot(sweep_df["threshold"], sweep_df["f2"], label="F2-Score (Clinical Target)", color="#34d399", lw=2.2, linestyle="-.")

    ax.axvline(optimal_threshold, color="#fbbf24", linestyle="--", lw=1.8, label=f"Optimal Threshold ({optimal_threshold:.2f})")
    ax.axvline(0.50, color="#94a3b8", linestyle=":", lw=1.5, label="Default Threshold (0.50)")

    ax.set_xlabel("Malignancy Probability Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Clinical Threshold Optimization (Out-of-Fold Validation)", fontweight="bold")
    ax.set_ylim(0.65, 1.02)
    ax.legend(loc="lower left", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax.grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_confusion_matrix_plot(
    cm_dict: dict[str, int], threshold: float, out_path: Path
) -> None:
    """Plot annotated confusion matrix at the optimized clinical threshold."""
    matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    labels = np.array(
        [
            [f"TN: {cm_dict['tn']}\n(Correct Benign)", f"FP: {cm_dict['fp']}\n(False Alarm)"],
            [f"FN: {cm_dict['fn']}\n(Missed Malignant)", f"TP: {cm_dict['tp']}\n(Correct Malignant)"],
        ]
    )

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        matrix,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=1.5,
        linecolor="#0f172a",
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_xticklabels(["Predicted Benign (0)", "Predicted Malignant (1)"])
    ax.set_yticklabels(["Actual Benign (0)", "Actual Malignant (1)"], rotation=0)
    ax.set_title(f"Test Confusion Matrix (Threshold = {threshold:.2f})", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_pipeline() -> dict[str, Any]:
    """Execute end-to-end training, feature selection, tuning, evaluation, and artifact export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    # 1. Load dataset & remap target: 1 = Malignant (positive clinical class), 0 = Benign
    dataset = load_breast_cancer(as_frame=True)
    X_full: pd.DataFrame = dataset.data
    y_full: np.ndarray = (dataset.target.values == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_full,
        y_full,
        test_size=0.20,
        stratify=y_full,
        random_state=RANDOM_STATE,
    )

    # 2. Pearson correlation filtering on training set
    kept_features, dropped_details, corr_matrix = pearson_correlation_filter(
        X_train, threshold=CORRELATION_THRESHOLD
    )
    save_correlation_heatmap(corr_matrix, PLOTS_DIR / "correlation_heatmap.png")

    X_train_corr = X_train[kept_features]
    X_test_corr = X_test[kept_features]

    # 3. Recursive Feature Elimination (RFE)
    rfe_estimator = RandomForestClassifier(
        n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
    )
    rfe = RFE(estimator=rfe_estimator, n_features_to_select=RFE_N_FEATURES, step=1)
    rfe.fit(X_train_corr, y_train)

    selected_features = [
        feat for feat, support in zip(kept_features, rfe.support_) if support
    ]
    rfe_rankings = {
        feat: int(rank) for feat, rank in zip(kept_features, rfe.ranking_)
    }

    X_train_sel = X_train_corr[selected_features]
    X_test_sel = X_test_corr[selected_features]

    # 4. Stratified K-Fold GridSearchCV for bagged Random Forest
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5, 10],
        "max_features": ["sqrt", "log2"],
        "bootstrap": [True],
    }

    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(X_train_sel, y_train)
    best_rf: RandomForestClassifier = grid_search.best_estimator_

    # 5. Clinical threshold optimization via out-of-fold training probabilities
    oof_probs = cross_val_predict(
        best_rf, X_train_sel, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    optimal_threshold, sweep_df = optimize_clinical_threshold(y_train, oof_probs)

    # 6. Held-out test evaluation (default 0.50 vs tuned threshold)
    test_probs = best_rf.predict_proba(X_test_sel)[:, 1]
    default_metrics = compute_classification_metrics(y_test, test_probs, threshold=0.50)
    tuned_metrics = compute_classification_metrics(
        y_test, test_probs, threshold=optimal_threshold
    )

    # 7. Gini feature importance & diagnostic plots
    importances = best_rf.feature_importances_
    gini_importance_map = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(selected_features, importances), key=lambda x: x[1], reverse=True
        )
    }

    save_gini_importance_plot(selected_features, importances, PLOTS_DIR / "gini_importance.png")
    save_roc_pr_curves(y_test, test_probs, PLOTS_DIR / "roc_pr_curves.png")
    save_threshold_plot(sweep_df, optimal_threshold, PLOTS_DIR / "threshold_optimization.png")
    save_confusion_matrix_plot(
        tuned_metrics["confusion_matrix"],
        optimal_threshold,
        PLOTS_DIR / "confusion_matrix.png",
    )

    # 8. Feature stats & real test samples for interactive frontend
    feature_stats = {}
    for feat in selected_features:
        col = X_full[feat]
        feature_stats[feat] = {
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
            "mean": round(float(col.mean()), 4),
            "median": round(float(col.median()), 4),
            "std": round(float(col.std()), 4),
            "benign_mean": round(float(X_full.loc[y_full == 0, feat].mean()), 4),
            "malignant_mean": round(float(X_full.loc[y_full == 1, feat].mean()), 4),
        }

    benign_indices = np.where(y_test == 0)[0][:3]
    malignant_indices = np.where(y_test == 1)[0][:3]
    sample_cases = {
        "benign": [
            {
                "id": f"Benign Case #{i + 1}",
                "actual_label": "Benign",
                "features": {
                    f: round(float(X_test_sel.iloc[idx][f]), 4)
                    for f in selected_features
                },
            }
            for i, idx in enumerate(benign_indices)
        ],
        "malignant": [
            {
                "id": f"Malignant Case #{i + 1}",
                "actual_label": "Malignant",
                "features": {
                    f: round(float(X_test_sel.iloc[idx][f]), 4)
                    for f in selected_features
                },
            }
            for i, idx in enumerate(malignant_indices)
        ],
    }

    summary = {
        "dataset": {
            "name": "Wisconsin Breast Cancer Diagnostic Dataset (sklearn.datasets.load_breast_cancer)",
            "total_samples": int(len(X_full)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "malignant_count": int(y_full.sum()),
            "benign_count": int((y_full == 0).sum()),
            "raw_features_count": int(X_full.shape[1]),
        },
        "feature_selection": {
            "correlation_threshold": CORRELATION_THRESHOLD,
            "features_after_correlation_filter": len(kept_features),
            "dropped_collinear_features": dropped_details,
            "rfe_selected_features": selected_features,
            "rfe_rankings": rfe_rankings,
        },
        "model": {
            "algorithm": "RandomForestClassifier (Bagged Ensemble)",
            "cv_folds": 5,
            "best_cv_roc_auc": round(float(grid_search.best_score_), 4),
            "best_params": grid_search.best_params_,
            "optimal_threshold": round(float(optimal_threshold), 3),
            "gini_importances": gini_importance_map,
        },
        "evaluation": {
            "default_threshold_metrics": default_metrics,
            "tuned_threshold_metrics": tuned_metrics,
        },
    }

    bundle = {
        "model": best_rf,
        "selected_features": selected_features,
        "optimal_threshold": float(optimal_threshold),
        "feature_stats": feature_stats,
        "sample_cases": sample_cases,
        "summary": summary,
    }

    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")
    with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_pipeline()
    print("=== Breast Cancer Random Forest Pipeline Complete ===")
    print(f"Raw features: {result['dataset']['raw_features_count']}")
    print(f"After Pearson filter (|r| <= {CORRELATION_THRESHOLD}): {result['feature_selection']['features_after_correlation_filter']}")
    print(f"After RFE selection: {len(result['feature_selection']['rfe_selected_features'])}")
    print(f"Best CV ROC-AUC: {result['model']['best_cv_roc_auc']}")
    print(f"Best Params: {result['model']['best_params']}")
    print(f"Optimal Clinical Threshold: {result['model']['optimal_threshold']}")
    print("Tuned Test Metrics:", json.dumps(result["evaluation"]["tuned_threshold_metrics"], indent=2))

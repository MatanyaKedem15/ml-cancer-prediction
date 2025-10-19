import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


RANDOM_STATE = 42
OUT_MODELS_DIR = os.path.join("models")
OUT_CHARTS_DIR = os.path.join("reports", "charts")
os.makedirs(OUT_MODELS_DIR, exist_ok=True)
os.makedirs(OUT_CHARTS_DIR, exist_ok=True)


def load_data():
    """Load sklearn breast_cancer dataset as DataFrame."""
    ds = load_breast_cancer()
    X = pd.DataFrame(ds.data, columns=ds.feature_names)
    y = pd.Series(ds.target, name="target")
    target_names = list(ds.target_names)  # ['malignant','benign'] usually
    return X, y, target_names


def basic_eda(X, y):
    """Optional minimal EDA prints; we keep it light for a script run."""
    print("=== DATA SHAPE ===")
    print("X:", X.shape, " y:", y.shape)
    print("\n=== TARGET DISTRIBUTION ===")
    counts = y.value_counts().sort_index()
    print({int(k): int(v) for k, v in counts.items()})


def get_models():
    """Return dict of candidate models (pipelines)."""
    models = {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_STATE))
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                random_state=RANDOM_STATE
            ))
        ]),
        "SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE))
        ]),
    }
    return models


def evaluate_model(name, model, X_test, y_test):
    """Compute metrics + curves. Return a dict with all results."""
    y_prob = model.predict_proba(X_test)[:, 1]  # positive class prob
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "name": name,
        "model": model,
        "accuracy": acc,
        "precision": pre,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc,
        "fpr": fpr,
        "tpr": tpr,
        "cm": cm,
    }


def plot_roc(results):
    plt.figure(figsize=(7, 5))
    for r in results:
        plt.plot(r["fpr"], r["tpr"], label=f'{r["name"]} (AUC={r["roc_auc"]:.3f})')
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    out = os.path.join(OUT_CHARTS_DIR, "roc_curves.png")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"[saved] {out}")


def plot_confusion_matrix(cm, labels=("0","1")):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           ylabel='True label', xlabel='Predicted label',
           title='Confusion Matrix (threshold=0.5)')

    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    fig.tight_layout()
    out = os.path.join(OUT_CHARTS_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"[saved] {out}")


def plot_feature_importance(model, feature_names):
    """Try to extract feature importances if available."""
    clf = None
    if hasattr(model, "named_steps"):
        # pipeline
        clf = model.named_steps.get("clf", None)
    else:
        clf = model

    importances = None
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        # logistic regression: take abs of coefficients (after scaling)
        coefs = getattr(clf, "coef_", None)
        if coefs is not None and coefs.ndim == 2:
            importances = np.abs(coefs[0])

    if importances is None:
        print("[info] model has no feature importances / coefficients to plot.")
        return

    idx = np.argsort(importances)[::-1][:15]  # top 15
    plt.figure(figsize=(8,6))
    plt.barh(range(len(idx)), importances[idx][::-1])
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx][::-1])
    plt.xlabel("Importance (abs)")
    plt.title("Top Feature Importance")
    plt.tight_layout()
    out = os.path.join(OUT_CHARTS_DIR, "feature_importance.png")
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"[saved] {out}")


def main():
    # 1) Load data
    X, y, target_names = load_data()
    basic_eda(X, y)

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3) Train multiple models
    models = get_models()
    results = []
    for name, model in models.items():
        print(f"\n[training] {name}")
        model.fit(X_train, y_train)
        r = evaluate_model(name, model, X_test, y_test)
        results.append(r)
        print(f"  accuracy={r['accuracy']:.3f} precision={r['precision']:.3f} "
              f"recall={r['recall']:.3f} f1={r['f1']:.3f} roc_auc={r['roc_auc']:.3f}")

    # 4) Pick best by ROC AUC
    best = max(results, key=lambda d: d["roc_auc"])
    print("\n=== BEST MODEL ===")
    print(best["name"], "AUC=", round(best["roc_auc"], 4))

    # 5) Save best model
    best_path = os.path.join(OUT_MODELS_DIR, "best_model.joblib")
    joblib.dump(best["model"], best_path)
    print(f"[saved] {best_path}")

    # 6) Charts
    plot_roc(results)
    plot_confusion_matrix(best["cm"], labels=[str(t) for t in sorted(y.unique())])
    plot_feature_importance(best["model"], X.columns.tolist())

    # Done
    print("\nDone ✅")


if __name__ == "__main__":
    main()

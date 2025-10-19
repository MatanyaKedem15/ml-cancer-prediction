# 🤖 Breast Cancer Prediction – ML Pipeline

A compact machine-learning project that predicts **breast cancer** classes using the classic sklearn dataset.  
It demonstrates a clean, end-to-end workflow: **EDA → training multiple models → evaluation → saving the best model → charts**.

---

## 🚀 Features
- Loads `sklearn.datasets.load_breast_cancer`
- Trains 3 models: **Logistic Regression**, **Random Forest**, **SVM (RBF)**
- Evaluates with: **Accuracy, Precision, Recall, F1, ROC-AUC**
- Saves the **best model** (`models/best_model.joblib`)
- Generates charts:
  - ROC curves (`roc_curves.png`)
  - Confusion Matrix (`confusion_matrix.png`)
  - Feature Importance (`feature_importance.png`, if supported)

---

## 📂 Project Structure
```
ml-cancer-prediction/
│
├─ src/
│  └─ run.py                 # Main script: EDA + training + evaluation + model saving
│
├─ models/                   # Automatically generated (saves the best-performing model)
│  └─ best_model.joblib
│
├─ reports/
│  └─ charts/                # Automatically generated (plots and visualizations)
│     ├─ roc_curves.png
│     ├─ confusion_matrix.png
│     └─ feature_importance.png   # (for models that support feature importance)
│
├─ requirements.txt
└─ README.md

```
---

## ⚙️ Setup
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

## ▶️ Run
```
python src/run.py
```

## 🧪 Metrics (example)
```
[training] LogReg
  accuracy=0.965 precision=0.972 recall=0.972 f1=0.972 roc_auc=0.994
[training] RandomForest
  accuracy=0.956 precision=0.965 recall=0.965 f1=0.965 roc_auc=0.991
[training] SVC
  accuracy=0.974 precision=0.980 recall=0.980 f1=0.980 roc_auc=0.997

=== BEST MODEL ===
SVC AUC= 0.9975
```

## 🧠 Notes
- Random seeds are set (random_state=42) for reproducibility.
- Feature importance is shown for models that support it (RF or coef-based).
- This project demonstrates a complete end-to-end machine learning workflow — from data exploration to model training, evaluation, and visualization.

## 👤 Author
**Matanya Kedem**

[LinkedIn](https://www.linkedin.com/in/USERNAME) • [GitHub](https://github.com/USERNAME)

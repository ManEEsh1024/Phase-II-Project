import os
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# PATHS
# =====================================================

FEATURE_PATH = "../../saved_models/mri/features"
MODEL_PATH = "../../saved_models/mri/ml_models"

# =====================================================
# LOAD FEATURES
# =====================================================

X_test = np.load(os.path.join(FEATURE_PATH, "test_features.npy"))
y_test = np.load(os.path.join(FEATURE_PATH, "test_labels.npy"))

# =====================================================
# LOAD MODELS
# =====================================================

knn = joblib.load(os.path.join(MODEL_PATH, "knn_model.pkl"))
svm = joblib.load(os.path.join(MODEL_PATH, "svm_model.pkl"))
rf = joblib.load(os.path.join(MODEL_PATH, "random_forest_model.pkl"))
xgb = joblib.load(os.path.join(MODEL_PATH, "xgboost_model.pkl"))

knn_scaler = joblib.load(os.path.join(MODEL_PATH, "knn_scaler.pkl"))
svm_scaler = joblib.load(os.path.join(MODEL_PATH, "svm_scaler.pkl"))

# =====================================================
# PROBABILITIES
# =====================================================

knn_prob = knn.predict_proba(knn_scaler.transform(X_test))
svm_prob = svm.predict_proba(svm_scaler.transform(X_test))
rf_prob = rf.predict_proba(X_test)
xgb_prob = xgb.predict_proba(X_test)

# =====================================================
# WEIGHTS (Validation Accuracies)
# =====================================================

weights = np.array([
    91.85,   # KNN
    95.00,   # SVM (replace with actual validation accuracy if different)
    83.37,   # Random Forest
    88.47    # XGBoost
])

weights = weights / weights.sum()

# =====================================================
# WEIGHTED SOFT VOTING
# =====================================================

ensemble_prob = (
      weights[0] * knn_prob
    + weights[1] * svm_prob
    + weights[2] * rf_prob
    + weights[3] * xgb_prob
)

final_prediction = np.argmax(ensemble_prob, axis=1)

# =====================================================
# RESULTS
# =====================================================

accuracy = accuracy_score(y_test, final_prediction)

print("=" * 60)
print("WEIGHTED SOFT VOTING ENSEMBLE")
print("=" * 60)

print(f"\nAccuracy : {accuracy*100:.2f}%")

class_names = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        final_prediction,
        target_names=class_names
    )
)

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        y_test,
        final_prediction
    )
)
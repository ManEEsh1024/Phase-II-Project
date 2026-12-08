import os
import joblib
import numpy as np

from scipy.stats import mode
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
# LOAD TEST FEATURES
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
# PREDICTIONS
# =====================================================

knn_pred = knn.predict(knn_scaler.transform(X_test))
svm_pred = svm.predict(svm_scaler.transform(X_test))
rf_pred = rf.predict(X_test)
xgb_pred = xgb.predict(X_test)

# =====================================================
# HARD VOTING
# =====================================================

predictions = np.vstack([
    knn_pred,
    svm_pred,
    rf_pred,
    xgb_pred
])

final_prediction = mode(
    predictions,
    axis=0,
    keepdims=False
).mode

# =====================================================
# RESULTS
# =====================================================

accuracy = accuracy_score(
    y_test,
    final_prediction
)

print("=" * 60)
print("HARD VOTING ENSEMBLE")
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
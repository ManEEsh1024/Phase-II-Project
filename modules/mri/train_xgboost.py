import os
import joblib
import numpy as np

from xgboost import XGBClassifier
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

os.makedirs(MODEL_PATH, exist_ok=True)

# =====================================================
# LOAD FEATURES
# =====================================================

X_train = np.load(os.path.join(FEATURE_PATH, "train_features.npy"))
y_train = np.load(os.path.join(FEATURE_PATH, "train_labels.npy"))

X_validation = np.load(os.path.join(FEATURE_PATH, "validation_features.npy"))
y_validation = np.load(os.path.join(FEATURE_PATH, "validation_labels.npy"))

X_test = np.load(os.path.join(FEATURE_PATH, "test_features.npy"))
y_test = np.load(os.path.join(FEATURE_PATH, "test_labels.npy"))

# =====================================================
# HYPERPARAMETER SEARCH
# =====================================================

print("=" * 60)
print("XGBOOST HYPERPARAMETER SEARCH")
print("=" * 60)

candidate_depth = [4, 6, 8]

best_accuracy = 0
best_depth = None

for depth in candidate_depth:

    model = XGBClassifier(
        objective="multi:softmax",
        num_class=4,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=depth,
        random_state=42,
        eval_metric="mlogloss"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)

    print(f"Max Depth = {depth} -> Validation Accuracy = {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_depth = depth

print("\nBest Max Depth :", best_depth)
print(f"Validation Accuracy : {best_accuracy*100:.2f}%")

# =====================================================
# RETRAIN
# =====================================================

print("\nRetraining XGBoost...")

final_model = XGBClassifier(
    objective="multi:softmax",
    num_class=4,
    n_estimators=200,
    learning_rate=0.1,
    max_depth=best_depth,
    random_state=42,
    eval_metric="mlogloss"
)

final_model.fit(X_train, y_train)

# =====================================================
# TEST
# =====================================================

predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"\nTest Accuracy : {accuracy*100:.2f}%")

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
        predictions,
        target_names=class_names
    )
)

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(
    final_model,
    os.path.join(
        MODEL_PATH,
        "xgboost_model.pkl"
    )
)

print("\nModel saved successfully.")
import os
import joblib
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
# FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_validation = scaler.transform(X_validation)
X_test = scaler.transform(X_test)

# =====================================================
# HYPERPARAMETER SEARCH
# =====================================================

print("=" * 60)
print("SVM HYPERPARAMETER SEARCH")
print("=" * 60)

candidate_C = [1, 10]
candidate_kernel = ["rbf"]

best_accuracy = 0
best_C = None
best_kernel = None

for kernel in candidate_kernel:

    for C in candidate_C:

        model = SVC(
            C=C,
            kernel=kernel,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        print(
            f"Kernel={kernel:<6}  C={C:<4}  Validation Accuracy={accuracy*100:.2f}%"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_C = C
            best_kernel = kernel

print("\nBest Parameters")
print("----------------")
print(f"Kernel : {best_kernel}")
print(f"C       : {best_C}")
print(f"Validation Accuracy : {best_accuracy*100:.2f}%")

# =====================================================
# RETRAIN
# =====================================================

print("\nRetraining SVM...")

final_model = SVC(
    C=best_C,
    kernel=best_kernel,
    probability=True,
    random_state=42
)

final_model.fit(X_train, y_train)

# =====================================================
# TEST
# =====================================================

predictions = final_model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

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
        "svm_model.pkl"
    )
)

joblib.dump(
    scaler,
    os.path.join(
        MODEL_PATH,
        "svm_scaler.pkl"
    )
)

print("\nSVM model saved successfully.")
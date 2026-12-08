import os
import joblib
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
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
# NORMALIZATION
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_validation = scaler.transform(X_validation)

X_test = scaler.transform(X_test)

# =====================================================
# HYPERPARAMETER SEARCH
# =====================================================

candidate_k = [3, 5, 7, 9, 11]

best_accuracy = 0
best_k = None

print("=" * 60)
print("KNN HYPERPARAMETER SEARCH")
print("=" * 60)

for k in candidate_k:

    model = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    print(f"k = {k:<2}  Validation Accuracy = {accuracy*100:.2f}%")

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_k = k

print("\nBest k :", best_k)
print(f"Validation Accuracy : {best_accuracy*100:.2f}%")

# =====================================================
# RETRAIN USING BEST K
# =====================================================

print("\nRetraining KNN using best k...")

final_model = KNeighborsClassifier(
    n_neighbors=best_k,
    metric="euclidean"
)

final_model.fit(X_train, y_train)

# =====================================================
# TEST SET EVALUATION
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

print("\nClass Labels")

for i, cls in enumerate(class_names):

    print(f"{i} -> {cls}")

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
        "knn_model.pkl"
    )
)

joblib.dump(
    scaler,
    os.path.join(
        MODEL_PATH,
        "knn_scaler.pkl"
    )
)

print("\nModel saved successfully.")
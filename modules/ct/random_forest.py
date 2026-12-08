import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# CONFIGURATION
# =====================================================

FEATURE_PATH = "../../saved_models/ct/features"

MODEL_PATH = "../../saved_models/ct"

os.makedirs(MODEL_PATH, exist_ok=True)

# =====================================================
# LOAD FEATURES
# =====================================================

train_features = np.load(
    os.path.join(FEATURE_PATH, "train_features.npy")
)

train_labels = np.load(
    os.path.join(FEATURE_PATH, "train_labels.npy")
)

validation_features = np.load(
    os.path.join(FEATURE_PATH, "validation_features.npy")
)

validation_labels = np.load(
    os.path.join(FEATURE_PATH, "validation_labels.npy")
)

test_features = np.load(
    os.path.join(FEATURE_PATH, "test_features.npy")
)

test_labels = np.load(
    os.path.join(FEATURE_PATH, "test_labels.npy")
)

# =====================================================
# HYPERPARAMETER SEARCH
# =====================================================

candidate_trees = [100, 200, 300, 400, 500]

best_model = None

best_trees = None

best_accuracy = 0

print("=" * 60)
print("RANDOM FOREST HYPERPARAMETER SEARCH")
print("=" * 60)

for trees in candidate_trees:

    model = RandomForestClassifier(

        n_estimators=trees,

        random_state=42,

        n_jobs=-1

    )

    model.fit(
        train_features,
        train_labels
    )

    predictions = model.predict(
        validation_features
    )

    accuracy = accuracy_score(
        validation_labels,
        predictions
    )

    print(
        f"Trees = {trees:<3} Validation Accuracy = {accuracy:.2%}"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_trees = trees

        best_model = model

# =====================================================
# TEST SET
# =====================================================

print("\nBest Number of Trees :", best_trees)

print(
    "Validation Accuracy :",
    f"{best_accuracy:.2%}"
)

test_predictions = best_model.predict(
    test_features
)

test_accuracy = accuracy_score(
    test_labels,
    test_predictions
)

print("\n" + "=" * 60)

print("FINAL TEST RESULTS")

print("=" * 60)

print(f"\nTest Accuracy : {test_accuracy:.2%}")

print("\nClassification Report\n")

print(

    classification_report(

        test_labels,

        test_predictions,

        target_names=[

            "Hemorrhage",

            "Normal"

        ]

    )

)

print("\nConfusion Matrix\n")

print(

    confusion_matrix(

        test_labels,

        test_predictions

    )

)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(

    best_model,

    os.path.join(

        MODEL_PATH,

        "random_forest.pkl"

    )

)

print("\nRandom Forest model saved successfully.")
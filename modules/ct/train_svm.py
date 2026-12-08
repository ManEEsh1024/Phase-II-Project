import os
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.svm import SVC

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
# SEARCH SPACE
# =====================================================

search_space = [

    ("linear", 0.01),
    ("linear", 0.1),
    ("linear", 1),
    ("linear", 10),

    ("rbf", 0.1),
    ("rbf", 1),
    ("rbf", 10),
    ("rbf", 100)

]

best_model = None

best_kernel = None

best_c = None

best_accuracy = 0

print("=" * 60)
print("SVM HYPERPARAMETER SEARCH")
print("=" * 60)

# =====================================================
# GRID SEARCH
# =====================================================

for kernel, c in search_space:

    print(f"\nTraining Kernel={kernel:<6} C={c}")

    model = SVC(

        kernel=kernel,

        C=c,

        gamma="scale"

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
        f"Validation Accuracy = {accuracy:.2%}"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_kernel = kernel

        best_c = c

        best_model = model

# =====================================================
# TEST
# =====================================================

print("\n")
print("=" * 60)

print("BEST MODEL")

print("=" * 60)

print(f"Kernel               : {best_kernel}")

print(f"C                    : {best_c}")

print(f"Validation Accuracy  : {best_accuracy:.2%}")

test_predictions = best_model.predict(

    test_features

)

test_accuracy = accuracy_score(

    test_labels,

    test_predictions

)

print("\n")
print("=" * 60)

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

        "svm.pkl"

    )

)

print("\nSVM model saved successfully.")
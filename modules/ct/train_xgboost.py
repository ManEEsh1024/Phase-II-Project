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
# HYPERPARAMETERS
# =====================================================

candidate_depths = [4, 6, 8]

candidate_learning_rates = [0.05, 0.1]

best_model = None

best_depth = None

best_lr = None

best_accuracy = 0

print("=" * 60)
print("XGBOOST HYPERPARAMETER SEARCH")
print("=" * 60)

# =====================================================
# GRID SEARCH
# =====================================================

for depth in candidate_depths:

    for lr in candidate_learning_rates:

        model = XGBClassifier(

            n_estimators=200,

            max_depth=depth,

            learning_rate=lr,

            subsample=0.8,

            colsample_bytree=0.8,

            objective="binary:logistic",

            eval_metric="logloss",

            random_state=42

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

            f"Depth = {depth:<2}  LR = {lr:<4}  Validation Accuracy = {accuracy:.2%}"

        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_depth = depth

            best_lr = lr

            best_model = model

# =====================================================
# TEST SET
# =====================================================

print("\nBest Parameters")

print(f"Max Depth      : {best_depth}")

print(f"Learning Rate  : {best_lr}")

print(f"Validation Acc : {best_accuracy:.2%}")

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

        "xgboost.pkl"

    )

)

print("\nXGBoost model saved successfully.")
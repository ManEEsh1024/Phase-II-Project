import os
import joblib
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE = "../../saved_models/ct"

FEATURE_DIR = os.path.join(BASE, "features")

CNN_PATH = os.path.join(BASE, "best_model.keras")
SVM_PATH = os.path.join(BASE, "svm.pkl")
RF_PATH = os.path.join(BASE, "random_forest.pkl")
XGB_PATH = os.path.join(BASE, "xgboost.pkl")


# ============================================================
# LOAD FEATURES
# ============================================================

print("=" * 60)
print("LOADING FEATURES")
print("=" * 60)

X_val = np.load(
    os.path.join(FEATURE_DIR, "validation_features.npy")
)

y_val = np.load(
    os.path.join(FEATURE_DIR, "validation_labels.npy")
)

X_test = np.load(
    os.path.join(FEATURE_DIR, "test_features.npy")
)

y_test = np.load(
    os.path.join(FEATURE_DIR, "test_labels.npy")
)

print("Validation Features :", X_val.shape)
print("Validation Labels   :", y_val.shape)

print("Testing Features    :", X_test.shape)
print("Testing Labels      :", y_test.shape)


# ============================================================
# LOAD MODELS
# ============================================================

print()
print("=" * 60)
print("LOADING MODELS")
print("=" * 60)

cnn = tf.keras.models.load_model(CNN_PATH)

svm = joblib.load(SVM_PATH)

rf = joblib.load(RF_PATH)

xgb = joblib.load(XGB_PATH)

print("CNN loaded")
print("SVM loaded")
print("Random Forest loaded")
print("XGBoost loaded")


# ============================================================
# MODEL PREDICTIONS
# ============================================================

print()
print("=" * 60)
print("GENERATING MODEL PREDICTIONS")
print("=" * 60)


# ------------------------------------------------------------
# CNN
# ------------------------------------------------------------

print("CNN...")

# IMPORTANT:
# CNN predictions cannot be generated from feature vectors.
# We use the saved CNN only if prediction arrays were already
# generated separately.
#
# Therefore, for now we use the CNN's classification output
# from the feature vectors through its final Dense layer.

cnn_head = cnn.layers[-1]

cnn_val_logits = cnn_head(X_val, training=False).numpy()
cnn_test_logits = cnn_head(X_test, training=False).numpy()


def softmax(x):

    x = x - np.max(x, axis=1, keepdims=True)

    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


cnn_val_prob = softmax(cnn_val_logits)

cnn_test_prob = softmax(cnn_test_logits)


# ------------------------------------------------------------
# SVM
# ------------------------------------------------------------

print("SVM...")

svm_val_score = svm.decision_function(X_val)

svm_test_score = svm.decision_function(X_test)


def svm_to_probability(score):

    # Binary SVM decision function
    scores = np.column_stack([
        -score,
        score
    ])

    return softmax(scores)


svm_val_prob = svm_to_probability(
    svm_val_score
)

svm_test_prob = svm_to_probability(
    svm_test_score
)


# ------------------------------------------------------------
# RANDOM FOREST
# ------------------------------------------------------------

print("Random Forest...")

rf_val_prob = rf.predict_proba(X_val)

rf_test_prob = rf.predict_proba(X_test)


# ------------------------------------------------------------
# XGBOOST
# ------------------------------------------------------------

print("XGBoost...")

xgb_val_prob = xgb.predict_proba(X_val)

xgb_test_prob = xgb.predict_proba(X_test)


print("All model predictions generated.")


# ============================================================
# INDIVIDUAL MODEL ACCURACIES
# ============================================================

print()
print("=" * 60)
print("INDIVIDUAL VALIDATION ACCURACIES")
print("=" * 60)


models_val = {

    "CNN": cnn_val_prob,

    "SVM": svm_val_prob,

    "Random Forest": rf_val_prob,

    "XGBoost": xgb_val_prob
}


for name, prob in models_val.items():

    pred = np.argmax(prob, axis=1)

    acc = accuracy_score(y_val, pred)

    print(f"{name:15s}: {acc * 100:.2f}%")


# ============================================================
# HARD VOTING
# ============================================================

print()
print("=" * 60)
print("HARD VOTING")
print("=" * 60)


cnn_val_pred = np.argmax(cnn_val_prob, axis=1)

svm_val_pred = np.argmax(svm_val_prob, axis=1)

rf_val_pred = np.argmax(rf_val_prob, axis=1)

xgb_val_pred = np.argmax(xgb_val_prob, axis=1)


votes = np.column_stack([
    cnn_val_pred,
    svm_val_pred,
    rf_val_pred,
    xgb_val_pred
])


hard_predictions = (
    np.sum(votes, axis=1) >= 2
).astype(int)


hard_val_acc = accuracy_score(
    y_val,
    hard_predictions
)


print(
    f"Hard Voting Validation Accuracy : "
    f"{hard_val_acc * 100:.2f}%"
)


# ============================================================
# EQUAL SOFT VOTING
# ============================================================

print()
print("=" * 60)
print("EQUAL SOFT VOTING")
print("=" * 60)


equal_prob = (
    cnn_val_prob
    + svm_val_prob
    + rf_val_prob
    + xgb_val_prob
) / 4


equal_pred = np.argmax(
    equal_prob,
    axis=1
)


equal_val_acc = accuracy_score(
    y_val,
    equal_pred
)


print(
    f"Equal Soft Voting Validation Accuracy : "
    f"{equal_val_acc * 100:.2f}%"
)


# ============================================================
# WEIGHT SEARCH
# ============================================================

print()
print("=" * 60)
print("WEIGHTED SOFT VOTING SEARCH")
print("=" * 60)


best_accuracy = 0

best_weights = None


# Weight increments
# 0.1 means weights such as:
# 0.1, 0.2, 0.3, etc.

weights = np.arange(
    0.1,
    1.1,
    0.1
)


for cnn_w in weights:

    for svm_w in weights:

        for rf_w in weights:

            for xgb_w in weights:

                total = (
                    cnn_w
                    + svm_w
                    + rf_w
                    + xgb_w
                )

                # Only use weights summing approximately to 1
                if abs(total - 1.0) > 0.001:
                    continue


                ensemble_prob = (

                    cnn_w * cnn_val_prob

                    + svm_w * svm_val_prob

                    + rf_w * rf_val_prob

                    + xgb_w * xgb_val_prob

                )


                prediction = np.argmax(
                    ensemble_prob,
                    axis=1
                )


                accuracy = accuracy_score(
                    y_val,
                    prediction
                )


                if accuracy > best_accuracy:

                    best_accuracy = accuracy

                    best_weights = (
                        cnn_w,
                        svm_w,
                        rf_w,
                        xgb_w
                    )


print()
print("=" * 60)
print("BEST WEIGHTS")
print("=" * 60)

print(
    f"CNN          : {best_weights[0]:.1f}"
)

print(
    f"SVM          : {best_weights[1]:.1f}"
)

print(
    f"Random Forest: {best_weights[2]:.1f}"
)

print(
    f"XGBoost      : {best_weights[3]:.1f}"
)

print(
    f"Validation Accuracy : "
    f"{best_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL TEST ENSEMBLE
# ============================================================

print()
print("=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)


cnn_w, svm_w, rf_w, xgb_w = best_weights


test_ensemble_prob = (

    cnn_w * cnn_test_prob

    + svm_w * svm_test_prob

    + rf_w * rf_test_prob

    + xgb_w * xgb_test_prob

)


test_prediction = np.argmax(
    test_ensemble_prob,
    axis=1
)


test_accuracy = accuracy_score(
    y_test,
    test_prediction
)


print(
    f"Test Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("Classification Report")

print(
    classification_report(
        y_test,
        test_prediction,
        target_names=[
            "Hemorrhage",
            "Normal"
        ]
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("Confusion Matrix")

print(
    confusion_matrix(
        y_test,
        test_prediction
    )
)


# ============================================================
# SAVE ENSEMBLE CONFIGURATION
# ============================================================

ensemble_config = {

    "cnn_weight": float(cnn_w),

    "svm_weight": float(svm_w),

    "random_forest_weight": float(rf_w),

    "xgboost_weight": float(xgb_w),

    "validation_accuracy":
        float(best_accuracy),

    "test_accuracy":
        float(test_accuracy)

}


joblib.dump(
    ensemble_config,
    os.path.join(
        BASE,
        "ensemble_config.pkl"
    )
)


print()
print("=" * 60)
print("ENSEMBLE COMPLETED")
print("=" * 60)

print(
    "Configuration saved to:"
)

print(
    os.path.join(
        BASE,
        "ensemble_config.pkl"
    )
)
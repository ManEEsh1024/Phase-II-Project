import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Model

from data_loader import load_datasets

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "../../saved_models/mri/best_model.keras"

FEATURE_SAVE_PATH = "../../saved_models/mri/features"

os.makedirs(FEATURE_SAVE_PATH, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

# =====================================================
# LOAD MODEL
# =====================================================

model = tf.keras.models.load_model(MODEL_PATH)

# =====================================================
# BUILD FEATURE EXTRACTOR
# =====================================================

feature_extractor = Model(
    inputs=model.input,
    outputs=model.get_layer("feature_vector").output
)

# =====================================================
# EXTRACT FEATURES
# =====================================================

def extract_features(dataset, dataset_name):

    print(f"\nExtracting {dataset_name} features...")

    all_features = []
    all_labels = []

    for images, labels in dataset:

        features = feature_extractor(
            images,
            training=False
        )

        all_features.append(features.numpy())
        all_labels.append(labels.numpy())

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    print(f"{dataset_name} Feature Shape : {all_features.shape}")

    return all_features, all_labels

# =====================================================
# TRAIN
# =====================================================

train_features, train_labels = extract_features(
    train_dataset,
    "Training"
)

# =====================================================
# VALIDATION
# =====================================================

validation_features, validation_labels = extract_features(
    validation_dataset,
    "Validation"
)

# =====================================================
# TEST
# =====================================================

test_features, test_labels = extract_features(
    test_dataset,
    "Testing"
)

# =====================================================
# SAVE FEATURES
# =====================================================

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "train_features.npy"
    ),
    train_features
)

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "train_labels.npy"
    ),
    train_labels
)

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "validation_features.npy"
    ),
    validation_features
)

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "validation_labels.npy"
    ),
    validation_labels
)

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "test_features.npy"
    ),
    test_features
)

np.save(
    os.path.join(
        FEATURE_SAVE_PATH,
        "test_labels.npy"
    ),
    test_labels
)

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print("\nSaved To")

print(FEATURE_SAVE_PATH)
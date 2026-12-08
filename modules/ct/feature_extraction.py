import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Model

from data_loader import load_datasets

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "../../saved_models/ct/best_model.keras"

FEATURE_PATH = "../../saved_models/ct/features"

os.makedirs(FEATURE_PATH, exist_ok=True)

# =====================================================
# LOAD MODEL
# =====================================================

model = tf.keras.models.load_model(MODEL_PATH)

feature_extractor = Model(

    inputs=model.input,

    outputs=model.get_layer(
        "global_average_pooling2d"
    ).output

)

print("=" * 60)
print("FEATURE EXTRACTOR")
print("=" * 60)

feature_extractor.summary()

# =====================================================
# LOAD DATA
# =====================================================

train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(dataset, name):

    print(f"\nExtracting {name} Features...")

    features = feature_extractor.predict(

        dataset,

        verbose=1

    )

    labels = np.concatenate(

        [y.numpy() for _, y in dataset],

        axis=0

    )

    print(f"{name} Shape : {features.shape}")

    return features, labels


train_features, train_labels = extract_features(

    train_dataset,

    "Training"

)

validation_features, validation_labels = extract_features(

    validation_dataset,

    "Validation"

)

test_features, test_labels = extract_features(

    test_dataset,

    "Testing"

)

# =====================================================
# SAVE
# =====================================================

np.save(

    os.path.join(
        FEATURE_PATH,
        "train_features.npy"
    ),

    train_features

)

np.save(

    os.path.join(
        FEATURE_PATH,
        "train_labels.npy"
    ),

    train_labels

)

np.save(

    os.path.join(
        FEATURE_PATH,
        "validation_features.npy"
    ),

    validation_features

)

np.save(

    os.path.join(
        FEATURE_PATH,
        "validation_labels.npy"
    ),

    validation_labels

)

np.save(

    os.path.join(
        FEATURE_PATH,
        "test_features.npy"
    ),

    test_features

)

np.save(

    os.path.join(
        FEATURE_PATH,
        "test_labels.npy"
    ),

    test_labels

)

print("\n")
print("=" * 60)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 60)

print(f"Saved To : {FEATURE_PATH}")
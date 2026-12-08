import os
import pickle
import tensorflow as tf

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from data_loader import load_datasets
from model import build_model

# =====================================================
# CONFIGURATION
# =====================================================

BACKBONE = "mobilenet"

EPOCHS = 20

LEARNING_RATE = 0.001

MODEL_SAVE_PATH = "../../saved_models/mri"

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

print("=" * 60)
print("MRI TRAINING")
print("=" * 60)

print("\nClasses:")

for i, cls in enumerate(class_names):
    print(f"{i} -> {cls}")

# =====================================================
# BUILD MODEL
# =====================================================

model = build_model(
    backbone=BACKBONE,
    trainable=False
)

# =====================================================
# COMPILE MODEL
# =====================================================

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================================
# CALLBACKS
# =====================================================

checkpoint = ModelCheckpoint(
    filepath=os.path.join(
        MODEL_SAVE_PATH,
        "best_model.keras"
    ),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stopping,
    reduce_lr
]

# =====================================================
# TRAIN MODEL
# =====================================================

print("\nStarting Training...\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nTraining Completed Successfully!")

# =====================================================
# SAVE FINAL MODEL
# =====================================================

model.save(
    os.path.join(
        MODEL_SAVE_PATH,
        "final_model.keras"
    )
)

# =====================================================
# SAVE TRAINING HISTORY
# =====================================================

with open(
    os.path.join(
        MODEL_SAVE_PATH,
        "history.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )

print("\nModel and history saved successfully.")
import os
import pickle
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from data_loader import load_datasets
from model import build_model

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = "../../saved_models/ct"

os.makedirs(MODEL_PATH, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

# =====================================================
# COMPUTE CLASS WEIGHTS
# =====================================================

labels = []

for _, y in train_dataset:
    labels.extend(y.numpy())

labels = np.array(labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)

class_weights = {
    i: weights[i]
    for i in range(len(weights))
}

print("=" * 60)
print("CLASS WEIGHTS")
print("=" * 60)

print(class_weights)

# =====================================================
# BUILD MODEL
# =====================================================

model = build_model()

# =====================================================
# CALLBACKS
# =====================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=os.path.join(
        MODEL_PATH,
        "best_model.keras"
    ),

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

early_stop = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.2,

    patience=2,

    verbose=1,

    min_lr=1e-6

)

callbacks = [

    checkpoint,

    early_stop,

    reduce_lr

]

# =====================================================
# STAGE 1
# =====================================================

print("=" * 60)
print("STAGE 1")
print("Training Classification Head")
print("=" * 60)

history_stage1 = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=10,

    class_weight=class_weights,

    callbacks=callbacks

)

# =====================================================
# STAGE 2
# =====================================================

print("\n")
print("=" * 60)
print("STAGE 2")
print("Fine Tuning")
print("=" * 60)

base_model = model.layers[1]

base_model.trainable = True

for layer in base_model.layers[:-30]:

    layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=1e-5

    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

history_stage2 = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=10,

    class_weight=class_weights,

    callbacks=callbacks

)

# =====================================================
# SAVE FINAL MODEL
# =====================================================

model.save(

    os.path.join(

        MODEL_PATH,

        "final_model.keras"

    )

)

history = {

    "stage1": history_stage1.history,

    "stage2": history_stage2.history

}

with open(

    os.path.join(

        MODEL_PATH,

        "history.pkl"

    ),

    "wb"

) as file:

    pickle.dump(

        history,

        file

    )

print("\n")
print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(f"Model Saved To : {MODEL_PATH}")
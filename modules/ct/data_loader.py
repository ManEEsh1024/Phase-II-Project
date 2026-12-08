import tensorflow as tf

# =====================================================
# CONFIGURATION
# =====================================================

TRAIN_PATH = r"../../datasets/CT_processed/split_dataset/train"

VALIDATION_PATH = r"../../datasets/CT_processed/split_dataset/validation"

TEST_PATH = r"../../datasets/CT_processed/split_dataset/test"

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 16

SEED = 42

AUTOTUNE = tf.data.AUTOTUNE


# =====================================================
# LOAD DATASETS
# =====================================================

def load_datasets():

    train_dataset = tf.keras.utils.image_dataset_from_directory(

        TRAIN_PATH,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=False,

        seed=SEED,

        color_mode="rgb"

    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(

        VALIDATION_PATH,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=False,

        color_mode="rgb"

    )

    test_dataset = tf.keras.utils.image_dataset_from_directory(

        TEST_PATH,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=False,

        color_mode="rgb"

    )

    class_names = train_dataset.class_names

    # --------------------------------------------
    # Normalization
    # --------------------------------------------

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    train_dataset = train_dataset.map(

        lambda x, y: (normalization_layer(x), y),

        num_parallel_calls=AUTOTUNE

    )

    validation_dataset = validation_dataset.map(

        lambda x, y: (normalization_layer(x), y),

        num_parallel_calls=AUTOTUNE

    )

    test_dataset = test_dataset.map(

        lambda x, y: (normalization_layer(x), y),

        num_parallel_calls=AUTOTUNE

    )

    # --------------------------------------------
    # Prefetch
    # --------------------------------------------

    train_dataset = train_dataset.prefetch(AUTOTUNE)

    validation_dataset = validation_dataset.prefetch(AUTOTUNE)

    test_dataset = test_dataset.prefetch(AUTOTUNE)

    return (

        train_dataset,

        validation_dataset,

        test_dataset,

        class_names

    )


# =====================================================
# TEST
# =====================================================

if __name__ == "__main__":

    train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

    print("=" * 60)

    print("CT DATA LOADER")

    print("=" * 60)

    print("\nClasses\n")

    for index, name in enumerate(class_names):

        print(f"{index} -> {name}")

    print("\nTraining Batches")

    print(tf.data.experimental.cardinality(train_dataset).numpy())

    print("\nValidation Batches")

    print(tf.data.experimental.cardinality(validation_dataset).numpy())

    print("\nTesting Batches")

    print(tf.data.experimental.cardinality(test_dataset).numpy())

    print("\nDataset Loaded Successfully.")
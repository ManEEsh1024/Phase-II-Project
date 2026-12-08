import os
import random
import shutil
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

SOURCE_DATASET = r"../../datasets/MRI"

OUTPUT_DATASET = r"../../datasets/MRI_processed"

TRAIN_SPLIT = 0.70
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15

SEED = 42

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
)

random.seed(SEED)

# ==========================================================
# CREATE OUTPUT FOLDERS
# ==========================================================

splits = [
    "train",
    "validation",
    "test"
]

for split in splits:

    for class_folder in os.listdir(SOURCE_DATASET):

        class_path = os.path.join(
            SOURCE_DATASET,
            class_folder
        )

        if os.path.isdir(class_path):

            os.makedirs(
                os.path.join(
                    OUTPUT_DATASET,
                    split,
                    class_folder
                ),
                exist_ok=True
            )

# ==========================================================
# SPLIT DATASET
# ==========================================================

print("=" * 60)
print("MRI DATASET SPLITTING")
print("=" * 60)

total_images = 0

for class_name in sorted(os.listdir(SOURCE_DATASET)):

    class_path = os.path.join(
        SOURCE_DATASET,
        class_name
    )

    if not os.path.isdir(class_path):
        continue

    images = [

        image

        for image in os.listdir(class_path)

        if image.lower().endswith(IMAGE_EXTENSIONS)

    ]

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_SPLIT)

    validation_count = int(total * VALIDATION_SPLIT)

    test_count = total - train_count - validation_count

    train_images = images[:train_count]

    validation_images = images[
        train_count:
        train_count + validation_count
    ]

    test_images = images[
        train_count + validation_count:
    ]

    # --------------------------
    # Copy Training Images
    # --------------------------

    for image in train_images:

        shutil.copy2(

            os.path.join(class_path, image),

            os.path.join(
                OUTPUT_DATASET,
                "train",
                class_name,
                image
            )

        )

    # --------------------------
    # Copy Validation Images
    # --------------------------

    for image in validation_images:

        shutil.copy2(

            os.path.join(class_path, image),

            os.path.join(
                OUTPUT_DATASET,
                "validation",
                class_name,
                image
            )

        )

    # --------------------------
    # Copy Testing Images
    # --------------------------

    for image in test_images:

        shutil.copy2(

            os.path.join(class_path, image),

            os.path.join(
                OUTPUT_DATASET,
                "test",
                class_name,
                image
            )

        )

    total_images += total

    print(f"\n{class_name}")

    print(f"Total Images      : {total}")

    print(f"Training          : {len(train_images)}")

    print(f"Validation        : {len(validation_images)}")

    print(f"Testing           : {len(test_images)}")

# ==========================================================
# SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("DATASET SPLITTING COMPLETED")

print("=" * 60)

print(f"Total Images Processed : {total_images}")

print(f"Output Folder          : {OUTPUT_DATASET}")

print("\nTrain / Validation / Test")

print(f"{TRAIN_SPLIT:.0%} / {VALIDATION_SPLIT:.0%} / {TEST_SPLIT:.0%}")

print("\nDataset is ready for preprocessing and training.")
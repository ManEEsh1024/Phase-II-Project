import os
import shutil
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================

LABELS_CSV = r"../../datasets/CT_processed/labels.csv"

IMAGE_FOLDER = r"../../datasets/CT_processed/images"

OUTPUT_FOLDER = r"../../datasets/CT_processed/inspection"

# =====================================================
# FILTER
# =====================================================

PATIENT = "CQ500-CT-10"

START_SLICE = 90
END_SLICE = 91

# =====================================================
# LOAD LABELS
# =====================================================

df = pd.read_csv(LABELS_CSV)

# =====================================================
# FILTER ROWS
# =====================================================

filtered = df[
    (df["patient"] == PATIENT) &
    (df["slice"] >= START_SLICE) &
    (df["slice"] <= END_SLICE)
]

print(f"Found {len(filtered)} images.")

# =====================================================
# CREATE OUTPUT FOLDER
# =====================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# COPY IMAGES
# =====================================================

for _, row in filtered.iterrows():

    image_name = row["image"]

    label = row["label"]

    src = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    dst = os.path.join(
        OUTPUT_FOLDER,
        f"label_{label}_{image_name}"
    )

    shutil.copy2(src, dst)

    print(f"Copied: {image_name} (Label={label})")

print("\nDone.")
print(f"Images saved to:\n{OUTPUT_FOLDER}")
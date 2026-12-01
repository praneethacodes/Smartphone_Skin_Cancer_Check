import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

import matplotlib.pyplot as plt


# ==========================================
# SETTINGS
# ==========================================

IMAGE_SIZE = (160, 160)

IMAGE_FOLDER = "dataset/ISIC-images"

METADATA_FILE = "ham10000_metadata_2026-08-25.csv"

MODEL_PATH = "model/skin_model.keras"


# ==========================================
# LOAD METADATA
# ==========================================

print("Loading metadata...")

df = pd.read_csv(
    METADATA_FILE
)

print(
    "Total records:",
    len(df)
)


# ==========================================
# KEEP ONLY BENIGN AND MALIGNANT
# ==========================================

df = df[
    df["diagnosis_1"].isin(
        ["Benign", "Malignant"]
    )
].copy()


print("\nClass distribution:")

print(
    df["diagnosis_1"].value_counts()
)


# ==========================================
# CREATE IMAGE PATH
# ==========================================

df["image_path"] = df["isic_id"].apply(
    lambda x: os.path.join(
        IMAGE_FOLDER,
        x + ".jpg"
    )
)


# ==========================================
# REMOVE MISSING IMAGES
# ==========================================

df = df[
    df["image_path"].apply(
        os.path.exists
    )
].copy()


print(
    "\nImages found:",
    len(df)
)


# ==========================================
# CONVERT LABELS
# ==========================================

# Benign = 0
# Malignant = 1

df["label"] = df[
    "diagnosis_1"
].map(
    {
        "Benign": 0,
        "Malignant": 1
    }
)


# ==========================================
# SAME VALIDATION SPLIT USED FOR TRAINING
# ==========================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


print(
    "\nValidation images:",
    len(val_df)
)


# ==========================================
# IMAGE LOADING FUNCTION
# ==========================================

def load_image(path):

    # Read image file
    image = tf.io.read_file(
        path
    )

    # Decode JPEG
    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    # Resize
    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    # Convert to float32
    image = tf.cast(
        image,
        tf.float32
    )

    # IMPORTANT:
    # DO NOT USE preprocess_input() HERE.
    #
    # The trained model already contains:
    #
    # MobileNetV2 preprocess_input()
    #
    # inside the model itself.

    return image


# ==========================================
# LOAD VALIDATION IMAGES
# ==========================================

images = []

labels = []


print(
    "\nLoading validation images..."
)


for _, row in val_df.iterrows():

    image = load_image(
        row["image_path"]
    )

    images.append(
        image.numpy()
    )

    labels.append(
        row["label"]
    )


# Convert to NumPy arrays

X_val = np.array(
    images,
    dtype=np.float32
)

y_val = np.array(
    labels
)


print(
    "\nValidation data shape:",
    X_val.shape
)

print(
    "Validation labels shape:",
    y_val.shape
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print(
    "\nLoading trained model..."
)


model = tf.keras.models.load_model(
    MODEL_PATH
)


print(
    "Model loaded successfully!"
)


# ==========================================
# MAKE PREDICTIONS
# ==========================================

print(
    "\nMaking predictions..."
)


predictions = model.predict(
    X_val,
    verbose=1
)


# ==========================================
# CONVERT PROBABILITY TO CLASS
# ==========================================

# Prediction:
#
# < 0.5  → Benign
# >= 0.5 → Malignant

y_pred = (
    predictions.flatten() >= 0.5
).astype(int)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_val,
    y_pred
)


print("\n")

print(
    "================================"
)

print(
    "       MODEL EVALUATION"
)

print(
    "================================"
)


print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print(
    "\nClassification Report:\n"
)


print(
    classification_report(
        y_val,
        y_pred,
        target_names=[
            "Benign",
            "Malignant"
        ],
        zero_division=0
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_val,
    y_pred
)


print(
    "\nConfusion Matrix:\n"
)


print(
    cm
)


# ==========================================
# CONFUSION MATRIX VISUALIZATION
# ==========================================

plt.figure(
    figsize=(6, 5)
)


plt.imshow(
    cm
)


plt.title(
    "Skin Lesion Classification - Confusion Matrix"
)


plt.xlabel(
    "Predicted Label"
)


plt.ylabel(
    "Actual Label"
)


plt.xticks(
    [0, 1],
    [
        "Benign",
        "Malignant"
    ]
)


plt.yticks(
    [0, 1],
    [
        "Benign",
        "Malignant"
    ]
)


# ==========================================
# DISPLAY VALUES INSIDE MATRIX
# ==========================================

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.colorbar()


plt.tight_layout()


# ==========================================
# SAVE CONFUSION MATRIX
# ==========================================

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()


print(
    "\nConfusion matrix saved as:"
)

print(
    "confusion_matrix.png"
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print(
    "\n================================"
)

print(
    "       EVALUATION COMPLETE"
)

print(
    "================================"
)

print(
    f"Validation Accuracy: {accuracy * 100:.2f}%"
)

print(
    "Confusion Matrix: confusion_matrix.png"
)
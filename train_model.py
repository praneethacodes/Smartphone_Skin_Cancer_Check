import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ==========================================
# SETTINGS
# ==========================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32

INITIAL_EPOCHS = 5
FINE_TUNE_EPOCHS = 8

IMAGE_FOLDER = "dataset/ISIC-images"
METADATA_FILE = "ham10000_metadata_2026-08-25.csv"


# ==========================================
# LOAD METADATA
# ==========================================

print("Loading metadata...")

df = pd.read_csv(METADATA_FILE)

df = df[
    df["diagnosis_1"].isin(["Benign", "Malignant"])
].copy()


# ==========================================
# CREATE IMAGE PATH
# ==========================================

df["image_path"] = df["isic_id"].apply(
    lambda x: os.path.join(
        IMAGE_FOLDER,
        x + ".jpg"
    )
)


# Remove missing images

df = df[
    df["image_path"].apply(os.path.exists)
].copy()


# Labels

df["label"] = df["diagnosis_1"].map({
    "Benign": 0,
    "Malignant": 1
})


print("\nDataset:")
print(df["diagnosis_1"].value_counts())


# ==========================================
# TRAIN / VALIDATION SPLIT
# ==========================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ==========================================
# IMAGE LOADER
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


# ==========================================
# CREATE DATASETS
# ==========================================

benign_df = train_df[
    train_df["label"] == 0
]

malignant_df = train_df[
    train_df["label"] == 1
]


print("\nBenign training images:", len(benign_df))
print("Malignant training images:", len(malignant_df))


# ==========================================
# BENIGN DATASET
# ==========================================

benign_dataset = tf.data.Dataset.from_tensor_slices(
    (
        benign_df["image_path"].values,
        benign_df["label"].values
    )
)

benign_dataset = benign_dataset.shuffle(
    2000,
    reshuffle_each_iteration=True
)

benign_dataset = benign_dataset.repeat()

benign_dataset = benign_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# MALIGNANT DATASET
# ==========================================

malignant_dataset = tf.data.Dataset.from_tensor_slices(
    (
        malignant_df["image_path"].values,
        malignant_df["label"].values
    )
)

malignant_dataset = malignant_dataset.shuffle(
    2000,
    reshuffle_each_iteration=True
)

malignant_dataset = malignant_dataset.repeat()

malignant_dataset = malignant_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# BALANCED DATASET
# ==========================================

train_dataset = tf.data.Dataset.sample_from_datasets(
    [
        benign_dataset,
        malignant_dataset
    ],
    weights=[0.5, 0.5]
)


# ==========================================
# DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.1),

    layers.RandomZoom(0.1),

    layers.RandomContrast(0.1)

])


# ==========================================
# MOBILE NET V2
# ==========================================

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)


# Initially freeze base model

base_model.trainable = False


# ==========================================
# BUILD MODEL
# ==========================================

inputs = layers.Input(
    shape=(160, 160, 3)
)


x = augmentation(inputs)


x = tf.keras.applications.mobilenet_v2.preprocess_input(
    x
)


x = base_model(
    x,
    training=False
)


x = layers.GlobalAveragePooling2D()(x)


x = layers.Dropout(0.4)(x)


outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)


model = models.Model(
    inputs,
    outputs
)


# ==========================================
# COMPILE
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(
            name="precision"
        ),
        tf.keras.metrics.Recall(
            name="recall"
        ),
        tf.keras.metrics.AUC(
            name="auc"
        )
    ]
)


# ==========================================
# CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=0.000001
    )

]


# ==========================================
# TRAINING
# ==========================================

steps_per_epoch = (
    len(train_df) // BATCH_SIZE
)

validation_steps = (
    len(val_df) // BATCH_SIZE
)


print("\n================================")
print("STARTING BALANCED TRAINING")
print("================================\n")


history1 = model.fit(

    train_dataset.batch(
        BATCH_SIZE
    ).prefetch(
        tf.data.AUTOTUNE
    ),

    steps_per_epoch=steps_per_epoch,

    validation_data=tf.data.Dataset.from_tensor_slices(
        (
            val_df["image_path"].values,
            val_df["label"].values
        )
    ).map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(
        BATCH_SIZE
    ).prefetch(
        tf.data.AUTOTUNE
    ),

    validation_steps=validation_steps,

    epochs=INITIAL_EPOCHS,

    callbacks=callbacks
)


# ==========================================
# FINE-TUNING
# ==========================================

print("\n================================")
print("STARTING FINE-TUNING")
print("================================\n")


base_model.trainable = True


# Freeze most layers
for layer in base_model.layers[:-30]:

    layer.trainable = False


# Keep BatchNorm layers frozen
for layer in base_model.layers:

    if isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = False


# Recompile with smaller learning rate

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(
            name="precision"
        ),
        tf.keras.metrics.Recall(
            name="recall"
        ),
        tf.keras.metrics.AUC(
            name="auc"
        )
    ]
)


history2 = model.fit(

    train_dataset.batch(
        BATCH_SIZE
    ).prefetch(
        tf.data.AUTOTUNE
    ),

    steps_per_epoch=steps_per_epoch,

    validation_data=tf.data.Dataset.from_tensor_slices(
        (
            val_df["image_path"].values,
            val_df["label"].values
        )
    ).map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(
        BATCH_SIZE
    ).prefetch(
        tf.data.AUTOTUNE
    ),

    validation_steps=validation_steps,

    epochs=FINE_TUNE_EPOCHS,

    callbacks=callbacks
)


# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs(
    "model",
    exist_ok=True
)


model.save(
    "model/skin_model.keras"
)


print("\n================================")
print("IMPROVED MODEL TRAINING COMPLETE!")
print("================================")

print(
    "Saved as: model/skin_model.keras"
)
"""
CancerNet - Breast Cancer Histopathology Classification
Full project script / notebook-style Python file.

This file is designed to:
- Download the Kaggle IDC dataset using kagglehub
- Prepare the dataset (scan folders, create train/val/test splits)
- Build a CNN (CancerNet) using Keras/TensorFlow
- Train the model with data augmentation
- Evaluate the model (accuracy, precision, recall, F1, confusion matrix)
- Save the trained model and training plots
- Answer the project questions from the prompt automatically

Run instructions:
- Ensure Python 3.8+ and packages in ``requirements.txt`` are installed.
- Run this file in a Jupyter notebook or as a script. If running as a script, consider increasing verbosity and ensuring you have a display for plots or save them to disk.

Notes:
- This script expects the `kagglehub` package to be configured and able to download datasets from Kaggle (it handles authentication via the environment or local config used by your machine).
- The dataset is large (~3.02GB) and may take time + disk space to download.
"""

# %%
# == SETTINGS & IMPORTS ==
import os
import sys
import math
import random
import shutil
import json
from glob import glob
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
                                     BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

# %%
# == PARAMETERS ==
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

image_size = (50, 50)   # dataset patches are 50x50
channels = 3
input_shape = (*image_size, channels)
BATCH_SIZE = 128
EPOCHS = 20
TEST_SIZE = 0.10   # final test split
VAL_SIZE = 0.10    # validation split from train
MODEL_DIR = Path("output_model")
MODEL_DIR.mkdir(exist_ok=True)

# %%
# == DOWNLOAD DATASET USING KAGGLEHUB ==
# This will download the latest version and return the path where files are stored.
try:
    import kagglehub
except Exception as e:
    print("kagglehub is not installed or failed to import. Please install it via pip install kagglehub and configure Kaggle credentials.")
    raise

print("Starting dataset download via kagglehub... this may take a while")
path = kagglehub.dataset_download("paultimothymooney/breast-histopathology-images")
print("Dataset path:", path)

# %%
# == LOCATE IMAGE FILES ==
# The downloaded dataset folder structure may contain many nested folders. We'll scan recursively for image files (.png, .jpg).
base_path = Path(path)
image_patterns = list(base_path.rglob("*.png")) + list(base_path.rglob("*.jpg")) + list(base_path.rglob("*.jpeg"))
print(f"Found {len(image_patterns)} image files under the dataset path")

if len(image_patterns) == 0:
    raise RuntimeError("No image files found in the dataset path. Inspect the downloaded files manually.")

# %%
# == INFER LABELS FROM PARENT FOLDER NAMES ==
# The IDC dataset typically has folders where positive examples are in a directory containing '1' or 'class1'
# and negative examples contain '0' or 'class0'. We'll attempt to infer labels robustly by checking parent folder names.

def infer_label_from_path(p: Path):
    # Look at up to 3 level names for hints
    for part in list(p.parents)[:4]:
        name = part.name.lower()
        if 'class1' in name or '1' == name or 'pos' in name or 'positive' in name:
            return 1
        if 'class0' in name or '0' == name or 'neg' in name or 'negative' in name:
            return 0
    # fallback: try filename patterns
    fname = p.name.lower()
    if 'class1' in fname or '_1' in fname or '-1' in fname:
        return 1
    if 'class0' in fname or '_0' in fname or '-0' in fname:
        return 0
    # last resort: return None (we'll filter later)
    return None

records = []
for p in image_patterns:
    lbl = infer_label_from_path(p)
    records.append((str(p), lbl))

df = pd.DataFrame(records, columns=["path","label"]) 
print("Total files scanned:", len(df))
print(df['label'].value_counts(dropna=False))

# Filter files with known labels
df = df[df['label'].notna()].copy()
# convert label to int
df['label'] = df['label'].astype(int)
print("After filtering, files with labels:", len(df))
print(df['label'].value_counts())

# If label inference found very few labeled files, raise guidance for the user
if df.shape[0] < 1000:
    print("Warning: fewer than 1000 labeled images were inferred. You may need to inspect folder layout or adjust label inference logic.")

# %%
# == CREATE TRAIN / VALID / TEST SPLITS ==
trainval_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df['label'], random_state=RANDOM_SEED)
train_df, val_df = train_test_split(trainval_df, test_size=VAL_SIZE/(1 - TEST_SIZE), stratify=trainval_df['label'], random_state=RANDOM_SEED)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Save splits for reproducibility
splits_dir = MODEL_DIR / "splits"
splits_dir.mkdir(parents=True, exist_ok=True)
train_df.to_csv(splits_dir / "train.csv", index=False)
val_df.to_csv(splits_dir / "val.csv", index=False)
test_df.to_csv(splits_dir / "test.csv", index=False)

# %%
# == IMAGE LOADER / GENERATOR ==
# We'll build tf.data datasets for efficiency. Load images as RGB and normalize to [0,1].

def load_and_preprocess(path, label):
    path = tf.io.read_file(path)
    img = tf.image.decode_image(path, channels=3, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, image_size)
    return img, label

AUTOTUNE = tf.data.AUTOTUNE

def df_to_dataset(df_in, shuffle=True, batch_size=BATCH_SIZE):
    paths = df_in['path'].values
    labels = df_in['label'].values.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=2048, seed=RANDOM_SEED)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

train_ds = df_to_dataset(train_df, shuffle=True)
val_ds = df_to_dataset(val_df, shuffle=False)
test_ds = df_to_dataset(test_df, shuffle=False)

# Quick sanity batch
for x_batch, y_batch in train_ds.take(1):
    print("Batch shape:", x_batch.shape, y_batch.shape)

# %%
# == DATA AUGMENTATION LAYER ==
from tensorflow.keras import layers

data_augmentation = Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
])

# %%
# == BUILD CANCERNET MODEL ==

def build_cancernet(input_shape=input_shape):
    model = Sequential([
        layers.Input(shape=input_shape),
        data_augmentation,

        Conv2D(32, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2)),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model

model = build_cancernet()
model.summary()

# %%
# == CALLBACKS ==
checkpoint_path = MODEL_DIR / "best_cancernet.h5"
callbacks = [
    ModelCheckpoint(str(checkpoint_path), monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)
]

# %%
# == TRAIN ==
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)

# Save final model
model.save(MODEL_DIR / "cancernet_final.h5")

# %%
# == PLOT TRAINING CURVES ==
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig(MODEL_DIR / 'training_curves.png')
plt.show()

# %%
# == EVALUATE ON TEST SET ==
# Get model predictions on the test set
y_true = []
y_pred = []

for x_batch, y_batch in test_ds:
    preds = model.predict(x_batch)
    preds = (preds > 0.5).astype(int).reshape(-1)
    y_true.extend(y_batch.numpy().tolist())
    y_pred.extend(preds.tolist())

print("Test set size:", len(y_true))
print(classification_report(y_true, y_pred, digits=4))
cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix:\n", cm)

# Save confusion matrix figure
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix')
plt.colorbar()
plt.xlabel('Predicted')
plt.ylabel('True')
plt.xticks([0,1])
plt.yticks([0,1])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], horizontalalignment='center', color='white')
plt.savefig(MODEL_DIR / 'confusion_matrix.png')
plt.show()

# %%
# == ANSWER THE PROJECT QUESTIONS AUTOMATICALLY ==
answers = {}
answers['train_count'] = len(train_df)
answers['val_count'] = len(val_df)
answers['test_count'] = len(test_df)
answers['train_test_split'] = f"Train: {answers['train_count']}, Val: {answers['val_count']}, Test: {answers['test_count']}"
answers['epochs_run'] = EPOCHS

# Accuracy after 5 and 10 epochs (if available in history)
if len(history.history['accuracy']) >= 5:
    answers['accuracy_after_5_epochs'] = history.history['val_accuracy'][4]
else:
    answers['accuracy_after_5_epochs'] = None
if len(history.history['accuracy']) >= 10:
    answers['accuracy_after_10_epochs'] = history.history['val_accuracy'][9]
else:
    answers['accuracy_after_10_epochs'] = None

# Overfitting/Underfitting check (simple heuristic)
train_acc_final = history.history['accuracy'][-1]
val_acc_final = history.history['val_accuracy'][-1]

if train_acc_final - val_acc_final > 0.06:
    overfit_status = 'Likely overfitting (train accuracy much higher than validation accuracy).'
elif val_acc_final - train_acc_final > 0.06:
    overfit_status = 'Likely underfitting (validation accuracy higher than train accuracy - unusual).'
else:
    overfit_status = 'Model appears reasonably well matched (no strong signs of over/underfitting).'

answers['overfit_status'] = overfit_status

# Save answers to JSON
with open(MODEL_DIR / 'project_answers.json', 'w') as f:
    json.dump(answers, f, indent=2)

print("Project answers saved to:", MODEL_DIR / 'project_answers.json')
print(json.dumps(answers, indent=2))

# %%
# == USAGE & NEXT STEPS (PRINTED FOR THE USER) ==
print('\n\n--- RECOMMENDATIONS / NEXT STEPS ---')
print('1) If the model overfits, increase data augmentation, reduce model capacity or use stronger regularization.')
print('2) Consider transfer learning (ResNet50, EfficientNet) — often improves results significantly for histopathology images.')
print('3) To deploy in a hospital setting, build an inference pipeline that accepts WSIs (whole-slide images), extracts patches, runs CancerNet, aggregates patch-level predictions to slide-level scores, and presents results in a clinician dashboard.')
print('4) Model explainability: use Grad-CAM or Integrated Gradients to highlight areas used by the model for predictions.')

# Save a requirements.txt
reqs = [
    "tensorflow>=2.12",
    "numpy",
    "pandas",
    "matplotlib",
    "Pillow",
    "scikit-learn",
    "kagglehub",
]
with open(MODEL_DIR / 'requirements.txt', 'w') as f:
    f.write("\n".join(reqs))

print('\nAll artifacts saved under', MODEL_DIR)

# End of script

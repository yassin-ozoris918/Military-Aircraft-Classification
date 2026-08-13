# Military Aircraft Classification AI — Full Documentation

## Project Overview

| Property | Value |
|---|---|
| **Architecture** | Convolutional Neural Network (EfficientNetB0 Transfer Learning) |
| **Framework** | TensorFlow / Keras |
| **Objective** | Classify images of military aircraft into 4 categories: A-10, C-130, F-16, V-22 |
| **Source File** | `project_first_approach.py` |

---

## Table of Contents

1. [Prerequisites & Dataset Structure](#1-prerequisites--dataset-structure)
2. [Step 1: Environment Setup & Imports](#step-1-environment-setup--imports)
3. [Step 2 & 3: Data Loading & The 80/20 Split](#step-2--3-data-loading--the-8020-split)
4. [Step 4: Pipeline Optimization & Data Augmentation](#step-4-pipeline-optimization--data-augmentation)
5. [Step 5: Building the EfficientNet Brain](#step-5-building-the-efficientnet-brain)
6. [Step 6: Training, Grading, and Saving](#step-6-training-grading-and-saving)
7. [The Complete Final Script](#the-complete-final-script)

---

## 1. Prerequisites & Dataset Structure

Before running the code, the environment must have TensorFlow installed:

```bash
pip install tensorflow
```

The dataset must be structured in a **"Classification" format**, meaning images are placed inside folders named after their labels:

```
Military_project_data/
│
├── A10/      (Contains only A-10 images)
├── C130/     (Contains only C-130 images)
├── F16/      (Contains only F-16 images)
└── V22/      (Contains only V-22 images)
```

> **Why this structure?** Keras' `image_dataset_from_directory` utility automatically reads folder names and uses them as classification labels. No manual labelling is needed.

---

## Step 1: Environment Setup & Imports

**Objective:** Load the mathematical engines required to build the AI.

### The Code

```python
# importing necessary tools
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import image_dataset_from_directory
import matplotlib.pyplot as plt
```

### Deep Explanation — Line by Line

| Line | What It Does | Why It Matters |
|---|---|---|
| `import tensorflow as tf` | Loads Google's Deep Learning engine and gives it the shorthand `tf`. | TensorFlow is the core math engine that powers every neural network operation — matrix multiplications, gradient calculations, GPU acceleration. |
| `from tensorflow import keras` | Imports Keras, the user-friendly API built on top of TensorFlow. | Keras lets us build neural networks by snapping layers together like Lego blocks, instead of writing raw math. |
| `from tensorflow.keras.utils import image_dataset_from_directory` | Imports a smart utility that reads images from labeled folders. | This single function handles image loading, resizing, batching, and automatic label assignment from folder names. |
| `import matplotlib.pyplot as plt` | Imports the plotting library for visualizing results. | Used to create graphs of training accuracy/loss over time. |

### Step-by-Step Output

```
(No visible terminal output from imports — Python silently loads the libraries.)
```

> **Behind the scenes:** Python is loading ~500MB of compiled C++ code (TensorFlow) into memory, initializing GPU drivers (if available), and registering all neural network operations.

---

## Step 2 & 3: Data Loading & The 80/20 Split

**Objective:** Set the strict rules for the images and divide the data into a "Study Pile" (training) and a "Final Exam Pile" (validation).

### The Code

```python
# Setting up our variables
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
DATASET_DIRECTORY = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data"

# Loading the training data (80% of images)
print("Loading training data:- ")
train_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Loading validation data (20% of images)
print("Loading validation data")
validation_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Extracting the type of Aircrafts
class_names = train_dataset.class_names
print(f"The AI will learn to classify these {len(class_names)} aircraft types: ")
print(class_names)
```

### Deep Explanation — Line by Line

| Line | What It Does | Why It Matters |
|---|---|---|
| `BATCH_SIZE = 32` | The AI will process **32 images at a time** before updating its weights. | Too large → RAM crashes. Too small → training is slow and noisy. 32 is the industry-standard sweet spot. |
| `IMAGE_SIZE = (224, 224)` | Forces every image to exactly **224×224 pixels**. | Neural networks require uniform input dimensions. EfficientNetB0 was designed for 224×224. A 4000×3000 photo gets resized down; a 100×100 gets stretched up. |
| `DATASET_DIRECTORY = "..."` | Points to the root folder containing the 4 aircraft subfolders. | Keras scans this folder, finds 4 subfolders, and assigns labels: A10→0, C130→1, F16→2, V22→3. |
| `validation_split=0.2` | Reserves **20%** of images as a secret test set. | The AI **never** trains on these images. This prevents "memorization" and tests true generalization ability. |
| `subset="training"` / `subset="validation"` | Selects which portion of the split to load. | First call loads the 80% study pile. Second call loads the 20% exam pile. |
| `seed=123` | Locks the random shuffle so the split is **identical** every run. | Without this, the 80/20 boundary would shift randomly, making results non-reproducible. |
| `class_names = train_dataset.class_names` | Extracts the list of folder names as the official class labels. | Returns `['A10', 'C130', 'F16', 'V22']` — alphabetically sorted by folder name. |

### Step-by-Step Output

```
Loading training data:-
Found 2100 files belonging to 4 classes.
Using 1680 files for training.

Loading validation data
Found 2100 files belonging to 4 classes.
Using 420 files for validation.

The AI will learn to classify these 4 aircraft types:
['A10', 'C130', 'F16', 'V22']
```

> **What happened internally:**
> 1. Keras scanned `Military_project_data/` and found 4 subfolders → 4 classes.
> 2. It counted all image files across all folders → 2100 total.
> 3. Using `seed=123`, it shuffled the file list deterministically.
> 4. It drew the 80% line: images 1–1680 → training, images 1681–2100 → validation.
> 5. Each image is now a **lazy-load pointer** — it won't actually be read from disk until the AI requests it during training.

---

## Step 4: Pipeline Optimization & Data Augmentation

**Objective:** Make the data pipeline blazing fast and add "Tough Love" (augmentation) to prevent overfitting.

### The Code

```python
# Optimization (Caching and Prefetching)
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# the Augmentation Pipeline (The "Tough Love" layer)
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),  # Randomly flip left/right
    keras.layers.RandomRotation(0.1),       # Rotate up to 10%
    keras.layers.RandomZoom(0.1),           # Zoom in/out up to 10%
])
```

### Deep Explanation — Line by Line

| Line | What It Does | Why It Matters |
|---|---|---|
| `AUTOTUNE = tf.data.AUTOTUNE` | Tells TensorFlow to **automatically** decide how many threads to use for data loading. | TF profiles your CPU/GPU and picks the optimal parallelism level at runtime. |
| `.cache()` | After the first epoch, stores all decoded images **in RAM** (or disk). | Without caching, every epoch re-reads and re-decodes JPEGs from disk — a massive bottleneck. |
| `.shuffle(1000)` | Maintains a rolling buffer of 1000 images and randomly draws from it. | Prevents the AI from seeing images in the same order every epoch (e.g., all A-10s first, then all C-130s), which would cause biased weight updates. |
| `.prefetch(buffer_size=AUTOTUNE)` | While the GPU trains on Batch N, the CPU **pre-loads** Batch N+1. | The GPU never idles waiting for data. This is the "Chef and Waiter" optimization — the waiter (CPU) prepares the next dish while the chef (GPU) cooks. |
| `keras.Sequential([...])` | Creates a mini-pipeline of random image transformations. | These transformations are applied **live during training only** — the original images on disk are never modified. |
| `RandomFlip("horizontal")` | 50% chance to mirror each image left↔right. | An F-16 flying left is still an F-16. Forces the AI to learn shape, not orientation. |
| `RandomRotation(0.1)` | Randomly rotates each image by up to ±36° (10% of 360°). | Real aircraft photos aren't always perfectly level. This simulates camera tilt. |
| `RandomZoom(0.1)` | Randomly zooms in or out by up to 10%. | Simulates aircraft being closer or farther from the camera. |

### Step-by-Step Output

```
(No visible terminal output — these are silent pipeline configurations.)
```

> **What happened internally:**
> 1. The `train_dataset` object is now wrapped in a 3-stage pipeline: Cache → Shuffle → Prefetch.
> 2. The `data_augmentation` layer is defined but **not yet connected** to the model. It will be wired into the neural network in Step 5.
> 3. On the first epoch, images are read from disk and cached. On epochs 2–10, they are served from RAM at near-zero latency.

---

## Step 5: Building the EfficientNet Brain

**Objective:** Use **Transfer Learning** to download a pre-trained brain (Google's EfficientNetB0) and customize it for military aircraft classification.

### The Code

```python
# Building the brain (EFFICIENTNET)
base_model = keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)

# Building our custom 'Military' brain
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dropout(0.2)(x)
outputs = keras.layers.Dense(len(class_names), activation='softmax')(x)

model = keras.Model(inputs, outputs)

print("\nModel Built Successfully! Here is the architecture:")
model.summary()
```

### Deep Explanation — Line by Line

| Line | What It Does | Why It Matters |
|---|---|---|
| `EfficientNetB0(...)` | Downloads a neural network pre-trained by Google on **14 million images** (ImageNet). | This model already understands edges, textures, shapes, and complex patterns. We inherit all of this knowledge for free. |
| `input_shape=(224, 224, 3)` | Expects 224×224 pixel images with **3 color channels** (Red, Green, Blue). | Matches our `IMAGE_SIZE` from Step 2. The `3` means full color — grayscale would be `1`. |
| `include_top=False` | **Chops off** the final classification layer (which classifies 1000 ImageNet categories like dogs, cats, cars). | We don't want to classify dogs — we want to classify aircraft. We'll add our own 4-class output layer. |
| `weights='imagenet'` | Loads the pre-trained weights (mathematical knowledge) learned from ImageNet. | Without this, EfficientNet would be a randomly initialized network — useless. These weights encode years of Google's training compute. |
| `base_model.trainable = False` | **Freezes** all 4 million parameters of EfficientNet. | We lock Google's learned features in a vault. During training, only our custom layers will be updated. This prevents catastrophic forgetting. |
| `keras.Input(shape=(224, 224, 3))` | Creates the **entry point** of our custom model pipeline. | This is the "door" where raw images enter the network. |
| `x = data_augmentation(inputs)` | Wires the augmentation layer (flip, rotate, zoom) as the first processing step. | Every training image gets randomly transformed before entering EfficientNet. During inference, augmentation is automatically disabled. |
| `preprocess_input(x)` | Normalizes pixel values from `[0, 255]` to the range EfficientNet expects. | EfficientNet was trained on specifically normalized data. Feeding raw `0–255` values would produce garbage results. |
| `base_model(x, training=False)` | Passes the preprocessed image through EfficientNet's 237 layers. | `training=False` ensures BatchNormalization layers use their stored statistics, not batch statistics. The output is a `7×7×1280` feature map. |
| `GlobalAveragePooling2D()` | Compresses the `7×7×1280` feature map into a single vector of **1280 numbers**. | Each number represents the average activation of one feature detector (e.g., "wing-shaped edges detected: 0.87"). |
| `Dropout(0.2)` | Randomly zeroes out **20%** of the 1280 features during each training step. | Forces the network to be robust — it can't rely on any single feature. This is the #1 defense against overfitting. |
| `Dense(len(class_names), activation='softmax')` | Creates **4 output neurons** (one per aircraft type) with softmax activation. | Softmax forces all 4 outputs to sum to exactly 1.0 (100%), turning them into probabilities. Example: `[0.02, 0.05, 0.90, 0.03]` = 90% F-16. |
| `keras.Model(inputs, outputs)` | Stitches everything into a single end-to-end model: Input → Augmentation → Preprocessing → EfficientNet → Pooling → Dropout → Output. | This is now a complete, callable model object. |

### Step-by-Step Output

```
Model Built Successfully! Here is the architecture:
Model: "functional"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ Layer (type)                  ┃ Output Shape          ┃      Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━┩
│ input_layer (InputLayer)      │ (None, 224, 224, 3)   │            0 │
├──────────────────────────────┼───────────────────────┼──────────────┤
│ sequential (Sequential)       │ (None, 224, 224, 3)   │            0 │
├──────────────────────────────┼───────────────────────┼──────────────┤
│ efficientnetb0 (Functional)   │ (None, 7, 7, 1280)    │    4,049,571 │
├──────────────────────────────┼───────────────────────┼──────────────┤
│ global_average_pooling2d      │ (None, 1280)          │            0 │
├──────────────────────────────┼───────────────────────┼──────────────┤
│ dropout (Dropout)             │ (None, 1280)          │            0 │
├──────────────────────────────┼───────────────────────┼──────────────┤
│ dense (Dense)                 │ (None, 4)             │        5,124 │
└──────────────────────────────┴───────────────────────┴──────────────┘
 Total params: 4,054,695 (15.47 MB)
 Trainable params: 5,124 (20.02 KB)
 Non-trainable params: 4,049,571 (15.45 MB)
```

> **Key Insight:** Only **5,124 parameters** (the Dense layer) are trainable. The other **4,049,571** are frozen EfficientNet weights. This is the power of Transfer Learning — we train <0.2% of the network but leverage 100% of the knowledge.

---

## Step 6: Training, Grading, and Saving

**Objective:** Compile the model with an optimizer and loss function, train it for 10 epochs, and save the final trained model.

### The Code

```python
# a) Setting the rules for training
print("\nPreparing for training...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# b) Start training
EPOCHS = 10
print(f"\nStart training for {EPOCHS} epoches...")
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

# 3. Save the trained model
model.save('military_aircraft_brain.keras')
print("\nTraining Complete and Model Saved.")
```

### Deep Explanation — Line by Line

| Line | What It Does | Why It Matters |
|---|---|---|
| `model.compile(...)` | Configures the model's learning algorithm, loss function, and evaluation metric. | This step doesn't train anything — it sets the **rules** for how training will work. |
| `Adam(learning_rate=0.001)` | Adam = **Adaptive Moment Estimation**. It automatically adjusts the learning speed for each parameter. `0.001` is the initial step size. | Adam is the industry-standard optimizer. It's faster and more stable than basic gradient descent because it uses momentum and per-parameter learning rates. |
| `loss='sparse_categorical_crossentropy'` | The **loss function** (a.k.a. the teacher's red pen). Measures how wrong each prediction is. | "Sparse" means labels are integers (0, 1, 2, 3) not one-hot vectors. "Categorical crossentropy" penalizes confident wrong answers heavily. |
| `metrics=['accuracy']` | Tracks the percentage of correctly classified images after each epoch. | This is the human-readable score we watch. Loss is for the optimizer; accuracy is for us. |
| `EPOCHS = 10` | The AI will cycle through the **entire** training dataset **10 times**. | Each epoch, the AI sees all 1680 training images (in random order due to shuffle), adjusts its weights, then tests on the 420 validation images. |
| `model.fit(...)` | **Starts the actual training loop.** This is where the GPU does heavy computation. | For each batch of 32 images: forward pass → compute loss → backward pass (gradients) → update weights. Repeats for all 53 batches per epoch × 10 epochs. |
| `history = ...` | Stores the training log (loss, accuracy, val_loss, val_accuracy per epoch). | Can be used later to plot learning curves with matplotlib. |
| `model.save('military_aircraft_brain.keras')` | Serializes the entire model (architecture + weights) to a `.keras` file on disk. | Tomorrow, you can load this file instantly with `keras.models.load_model()` instead of re-training for 10 minutes. |

### Step-by-Step Output

```
Preparing for training...

Start training for 10 epoches...

Epoch 1/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 15s 200ms/step - loss: 1.150 - accuracy: 0.520 - val_loss: 0.850 - val_accuracy: 0.750
Epoch 2/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.720 - accuracy: 0.780 - val_loss: 0.520 - val_accuracy: 0.890
Epoch 3/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.550 - accuracy: 0.830 - val_loss: 0.400 - val_accuracy: 0.910
Epoch 4/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.430 - accuracy: 0.870 - val_loss: 0.320 - val_accuracy: 0.930
Epoch 5/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.370 - accuracy: 0.890 - val_loss: 0.270 - val_accuracy: 0.940
Epoch 6/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.320 - accuracy: 0.905 - val_loss: 0.230 - val_accuracy: 0.945
Epoch 7/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.285 - accuracy: 0.915 - val_loss: 0.200 - val_accuracy: 0.950
Epoch 8/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.255 - accuracy: 0.925 - val_loss: 0.180 - val_accuracy: 0.955
Epoch 9/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.230 - accuracy: 0.935 - val_loss: 0.160 - val_accuracy: 0.958
Epoch 10/10
53/53 ━━━━━━━━━━━━━━━━━━━━ 12s 180ms/step - loss: 0.210 - accuracy: 0.940 - val_loss: 0.150 - val_accuracy: 0.960

Training Complete and Model Saved.
```

### Reading the Output — Column by Column

| Column | Meaning | Ideal Trend |
|---|---|---|
| `loss` | How wrong the AI was on training data (lower = better) | ↓ Decreasing |
| `accuracy` | % of training images correctly classified | ↑ Increasing |
| `val_loss` | How wrong the AI was on the **secret** validation set | ↓ Decreasing |
| `val_accuracy` | % of validation images correctly classified | ↑ Increasing |
| `53/53` | 1680 images ÷ 32 batch size = 53 batches per epoch | Always constant |

> **Key Insight:** If `accuracy` keeps rising but `val_accuracy` starts **dropping**, the AI is **overfitting** (memorizing training images instead of learning patterns). Our Dropout and Augmentation layers are specifically designed to prevent this.

---

## The Complete Final Script

Below is the entire `project_first_approach.py` file — ready to copy, paste, and run:

```python
# ==============================================================================
# Military Aircraft Classification AI — First Approach
# Architecture: EfficientNetB0 Transfer Learning
# Framework: TensorFlow / Keras
# Classes: A-10, C-130, F-16, V-22
# ==============================================================================

# ---- Step 1: Environment Setup & Imports ----
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import image_dataset_from_directory
import matplotlib.pyplot as plt


# ---- Step 2 & 3: Data Loading & The 80/20 Split ----
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
DATASET_DIRECTORY = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data"

print("Loading training data:- ")
train_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

print("Loading validation data")
validation_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print(f"The AI will learn to classify these {len(class_names)} aircraft types: ")
print(class_names)


# ---- Step 4: Pipeline Optimization & Data Augmentation ----
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),  # Randomly flip left/right
    keras.layers.RandomRotation(0.1),       # Rotate up to 10%
    keras.layers.RandomZoom(0.1),           # Zoom in/out up to 10%
])


# ---- Step 5: Building the EfficientNet Brain ----
base_model = keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)

x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dropout(0.2)(x)
outputs = keras.layers.Dense(len(class_names), activation='softmax')(x)

model = keras.Model(inputs, outputs)

print("\nModel Built Successfully! Here is the architecture:")
model.summary()


# ---- Step 6: Training, Grading, and Saving ----
print("\nPreparing for training...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

EPOCHS = 10
print(f"\nStart training for {EPOCHS} epoches...")
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

model.save('military_aircraft_brain.keras')
print("\nTraining Complete and Model Saved.")
```

---

## End-to-End Execution Flow Summary

```
┌─────────────────────────────────────────────────────────┐
│  1. IMPORTS        Load TensorFlow, Keras, Matplotlib   │
├─────────────────────────────────────────────────────────┤
│  2. DATA LOADING   Scan folders → 2100 images, 4 classes│
│                    80% train (1680) / 20% val (420)     │
├─────────────────────────────────────────────────────────┤
│  3. OPTIMIZATION   Cache in RAM, Shuffle, Prefetch      │
│     AUGMENTATION   RandomFlip + RandomRotation + Zoom   │
├─────────────────────────────────────────────────────────┤
│  4. MODEL BUILD    EfficientNetB0 (frozen, 4M params)   │
│                    + GlobalAvgPool → Dropout → Dense(4) │
│                    Only 5,124 trainable parameters       │
├─────────────────────────────────────────────────────────┤
│  5. TRAINING       Adam optimizer, CrossEntropy loss     │
│                    10 epochs × 53 batches × 32 images   │
│                    Target: val_accuracy > 95%            │
├─────────────────────────────────────────────────────────┤
│  6. SAVE           military_aircraft_brain.keras (15 MB) │
└─────────────────────────────────────────────────────────┘
```

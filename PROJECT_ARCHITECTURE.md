# Military Aircraft Classification AI — Full Project Documentation

## Project Overview

This project implements a complete, end-to-end Deep Learning pipeline to classify images of military aircraft into four distinct categories: **A-10, C-130, F-16, and V-22**. 

The system is separated into three dedicated scripts:
1. **`project_first_approach.py`**: The training engine that builds and teaches the AI.
2. **`test_ai.py`**: The inference script that generates Intelligence Reports for new, unseen images.
3. **`grad_cam.py`**: The Explainable AI (XAI) auditor that mathematically proves *why* the AI made its decision by generating visual heatmaps.

---

# 1. The Core Training Engine (`project_first_approach.py`)

## Concept of Flow
This script is responsible for reading the dataset from the hard drive, preprocessing it, downloading a massive pre-trained brain from Google (EfficientNetB0), snapping on a custom classification layer, and training the network to recognize the 4 aircraft types. Finally, it saves the learned intelligence to the hard drive.

## Step-by-Step Code Explanation

### Step 1: Environment Setup & Imports
```python
import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras.utils import image_dataset_from_directory
import matplotlib.pyplot as plt
```
*   **Input:** None.
*   **What it does:** Loads the massive TensorFlow deep learning engine and Keras (the user-friendly API for building networks). 
*   **Output:** The script now has the mathematical capabilities to process neural networks.

### Step 2 & 3: Data Loading & The 80/20 Split
```python
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
DATASET_DIRECTORY = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data"  

train_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)
```
*   **Input:** Raw `.jpg` images from the hard drive.
*   **What it does:** Reads the folder structure to automatically figure out the labels (`A10`, `C130`, etc.). It forces every image to exactly `224x224` pixels. It takes exactly 80% of the images as a "Study Pile" (training) and locks away 20% as a "Secret Final Exam" (validation). `seed=123` ensures this shuffle is perfectly reproducible.
*   **Output:** Two dataset objects (`train_dataset` and `validation_dataset`) mapped in the computer's memory.

### Step 4: Pipeline Optimization & Data Augmentation
```python
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)

data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),      
    keras.layers.RandomZoom(0.1),          
])
```
*   **Input:** The raw dataset objects.
*   **What it does:** `cache` and `prefetch` implement the "Chef and Waiter" model, ensuring the GPU never waits for the hard drive. The `data_augmentation` layer applies "Tough Love" by randomly flipping, tilting, and zooming images live during training so the AI learns the actual aircraft structure, not just the background.
*   **Output:** A high-speed, infinitely-varying data pipeline.

### Step 5: Building the EfficientNet Brain
```python
base_model = keras.applications.EfficientNetB0(
    input_shape = (224, 224, 3), include_top = False, weights='imagenet' 
)
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = keras.applications.efficientnet.preprocess_input(x) 
x = base_model(x, training=False)

x = keras.layers.GlobalAveragePooling2D()(x) 
x = keras.layers.Dropout(0.2)(x)             
outputs = keras.layers.Dense(4, activation='softmax')(x)
model = keras.Model(inputs, outputs)
```
*   **Input:** Shape `(224, 224, 3)` tensors.
*   **What it does:** Downloads Google's EfficientNetB0 (trained on 14 million images). We set `include_top=False` to chop off the part that classifies dogs and cats. We freeze its 4 million parameters (`trainable = False`). We then add `Dropout(0.2)` to randomly shut off 20% of neurons to prevent overfitting, and route the logic into a final `Dense(4, 'softmax')` layer to output 4 exact probabilities for our military aircraft.
*   **Output:** A complete, end-to-end mathematical model.

### Step 6: Training and Saving
```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate = 0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(train_dataset, validation_data=validation_dataset, epochs=10)
model.save('military_aircraft_brain.keras')
```
*   **Input:** The compiled model and the training/validation datasets.
*   **What it does:** Uses the `Adam` optimizer (adaptive learning speed) to adjust the final weights to minimize the `loss` error. It runs for 10 full cycles (epochs). Finally, it serializes the entire brain to a 15MB file.
*   **Output:** `military_aircraft_brain.keras` saved to the hard drive.

---

# 2. Operational Inference (`test_ai.py`)

## Concept of Flow
This script acts as the "Intelligence Officer". It loads the pre-trained brain from Step 1, takes a single target image, prepares it exactly the same way as the training data, and asks the AI to evaluate it. It then formats the raw math into a human-readable Intelligence Report.

## Step-by-Step Code Explanation

### 1. Booting the System & Loading Target
```python
model = tf.keras.models.load_model('military_aircraft_brain.keras')
class_names = ['A10', 'C130', 'F16', 'V22']

TARGET_IMAGE_PATH = ".../C130/0a317b1280597e9e84d2891ee88a8bb2_1.jpg"
img = image.load_img(TARGET_IMAGE_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)
```
*   **Input:** The `.keras` file and the target `.jpg` image.
*   **What it does:** Loads the trained weights instantly into RAM. The image is loaded and forced to `224x224`. Neural networks strictly process "Batches" of data, so `tf.expand_dims` wraps our single image into a "Batch of 1" (shape changes from `224,224,3` to `1,224,224,3`).
*   **Output:** A normalized tensor ready for the AI.

### 2. Execution & The Intelligence Report
```python
predictions = model.predict(img_array)
probabilities = predictions[0]

winning_index = np.argmax(probabilities)
predicted_aircraft = class_names[winning_index]
confidence = probabilities[winning_index] * 100
```
*   **Input:** The prepared image tensor.
*   **What it does:** Pushes the image through the 237 layers of the network. `model.predict` spits out an array of raw floats like `[0.01, 0.97, 0.01, 0.01]`. `np.argmax()` mathematically finds the index of the highest number.
*   **Output:** A formatted report displaying the winning class and full probability breakdown.

---

# 3. Explainable AI / XAI (`grad_cam.py`) — Deep Structure Analysis

## The Core Concept: What is Grad-CAM?
**Grad-CAM** stands for *Gradient-weighted Class Activation Mapping*. Neural networks are notoriously known as "black boxes" — they give you an answer, but they don't tell you *how* they got it. Grad-CAM solves this using advanced calculus. 

It mathematically answers the question: **"If I slightly alter a specific pixel cluster in this image, how drastically does the AI's confidence in the 'C-130' classification drop?"** By calculating this sensitivity across the entire image, we can plot a geographic map of the AI's "attention span."

## The Keras Graph Disconnection Challenge
In modern TensorFlow (Keras v3), attempting to slice a "Model inside a Model" (because our EfficientNetB0 is nested inside our custom pipeline) breaks the symbolic mathematical graph, throwing an `Output is not connected to inputs` error. To circumvent this, this script uses an **eager manual forward pass loop** inside an AutoDiff tracker.

## Deep Dive: The Mathematical Execution

### 1. The AutoDiff Tracker & Forward Pass
```python
with tf.GradientTape() as tape:
    x = img_array
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer): continue
        
        try:
            x = layer(x, training=False)
        except TypeError:
            x = layer(x)
            
        if layer.name == 'efficientnetb0':
            conv_outputs = x
            tape.watch(conv_outputs)
            
    predictions = x
    loss = predictions[:, winning_index] 
```
*   **Input:** `img_array` (Tensor: `1 x 224 x 224 x 3`)
*   **The Tape:** `tf.GradientTape()` is TensorFlow's automatic differentiation engine. It sits in memory and acts like a tape recorder, logging every single mathematical operation applied to the tensors inside its `with` block.
*   **The Loop:** We manually feed the image tensor `x` to each layer in sequence. We explicitly pass `training=False` to disable the random geometric Data Augmentation and Dropout layers — we do not want the image spinning while we are trying to audit it!
*   **The Interception (`conv_outputs`):** When the loop reaches `efficientnetb0`, we capture its output. The shape of `conv_outputs` is `(1, 7, 7, 1280)`. 
    *   **What is `7x7x1280`?** It means EfficientNet has reduced the `224x224` image down to a highly abstract `7x7` spatial grid. However, for each of those 49 grid squares, the AI has calculated 1,280 different "feature filters" (e.g., Filter 1 might detect "wheels", Filter 12 might detect "propellers").
*   **The Watch Command:** `tape.watch(conv_outputs)` tells the calculus engine: *"Pay extreme attention to this 7x7x1280 grid. I will ask you for its derivatives later."*
*   **Output:** We extract the final `loss` (e.g., `0.97`), which is a singular scalar value representing the AI's confidence in the winning class (e.g., C-130).

### 2. The Calculus & Global Average Pooling
```python
grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
```
*   **Input:** The final `loss` (scalar) and the intercepted `conv_outputs` (`7x7x1280`).
*   **The Calculus:** `tape.gradient(loss, conv_outputs)` executes the chain rule backwards through the network. It calculates the partial derivative of the winning score with respect to every single value in the `7x7x1280` grid. 
*   **The Squeeze:** `tf.reduce_mean(...)` performs Global Average Pooling on the gradients. It squashes the spatial `7x7` grid down, resulting in a 1D vector of shape `(1280,)`. 
*   **What does this vector mean?** Each of the 1,280 numbers is an **Importance Weight**. It literally says: *"Feature Filter #42 (Propeller detector) has an importance score of +0.8 to the C-130 class, but Feature Filter #900 (Swept-wing detector) has an importance of -0.5."*

### 3. Matrix Multiplication & The ReLU Filter
```python
heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)
heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
heatmap = heatmap.numpy()
```
*   **Input:** `conv_outputs[0]` (Shape `7x7x1280`) and `pooled_grads` (Shape `1280x1`).
*   **The Matrix Multiplication (`@`):** We multiply every single spatial grid in the `conv_outputs` by its corresponding importance weight. We are collapsing the 1,280 dimensions down to a single, flat `7x7` matrix. 
*   **The ReLU Activation (`tf.maximum`):** We apply a `0` threshold. If an area of the image pushed the C-130 score *down* (a negative derivative), we set it to zero. We only want to visualize the pixels that actively voted *for* the C-130.
*   **Normalization:** We divide by `reduce_max` to scale the heatmap perfectly between `0.0` (ignored) and `1.0` (maximum AI focus).
*   **Output:** A raw 2D NumPy array (`7x7`) of intensity values.

### 4. OpenCV Visual Translation & Blending
```python
original_img = cv2.resize(cv2.imread(TARGET_IMAGE_PATH), (224, 224))

heatmap_resized = np.uint8(255 * cv2.resize(heatmap, (224, 224)))
heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

superimposed_img = cv2.addWeighted(heatmap_colored, 0.4, original_img, 0.6, 0)
```
*   **Input:** The `7x7` raw heatmap and the original `.jpg`.
*   **Interpolation (`cv2.resize`):** OpenCV mathematically stretches the tiny `7x7` abstract grid back up to a `224x224` pixel grid using bilinear interpolation.
*   **Color Mapping:** `cv2.applyColorMap` converts the `0.0 - 1.0` intensity values into a `0 - 255` heat spectrum using the `JET` colormap. `0` becomes Dark Blue (cold/ignored), and `255` becomes Deep Red (hot/heavy focus).
*   **Alpha Blending (`cv2.addWeighted`):** OpenCV mathematically merges the two images pixel-by-pixel. The thermal image is set to 40% opacity (`0.4`), and the original image is set to 60% opacity (`0.6`).
*   **Final Visual Output:** A stunning, highly interpretable image that proves the AI is focusing heavily on the structural tail fin and nose geometry of the C-130 to make its accurate classification, successfully ignoring the background sky.

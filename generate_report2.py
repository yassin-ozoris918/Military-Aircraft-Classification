from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

def heading(text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = RGBColor(0, 51, 102) if level == 1 else RGBColor(0, 76, 153)
    return p

def body(text):
    p = doc.add_paragraph(text)
    p.runs[0].font.size = Pt(11) if p.runs else None
    return p

def code(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0, 100, 0)
    return p

def bullet(items):
    for item in items:
        p = doc.add_paragraph(item, style='List Bullet')
        p.runs[0].font.size = Pt(11)

# ─── COVER ────────────────────────────────────────────────────────────────────
t = doc.add_paragraph('MILITARY AIRCRAFT CLASSIFICATION AI')
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.runs[0].font.size = Pt(28)
t.runs[0].font.bold = True
t.runs[0].font.color.rgb = RGBColor(0, 51, 102)

s = doc.add_paragraph('Comprehensive Final Project Report')
s.alignment = WD_ALIGN_PARAGRAPH.CENTER
s.runs[0].font.size = Pt(16)
s.runs[0].font.italic = True

doc.add_paragraph('Architecture: EfficientNetB0 Transfer Learning | Framework: TensorFlow / Keras').alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('Classes: A-10  •  C-130  •  F-16  •  V-22').alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_page_break()

# ─── 1. PROJECT OVERVIEW ──────────────────────────────────────────────────────
heading('1. Project Overview')
body('This project implements a complete end-to-end Deep Learning pipeline to classify images of military aircraft into four distinct operational categories. The system is purpose-built for fine-grained aerial recognition using state-of-the-art transfer learning techniques.')
bullet([
    'Architecture: Convolutional Neural Network — EfficientNetB0 Transfer Learning',
    'Framework: TensorFlow / Keras',
    'Classes: A-10 Thunderbolt II, C-130 Hercules, F-16 Fighting Falcon, V-22 Osprey',
    'Total Images in Dataset: 5,360 images',
    'Training Set: 4,288 images (80%)',
    'Validation Set: 1,072 images (20%)',
])
body('The project is divided into two major systems:')
bullet([
    'System 1 — Training Engine (project_first_approach.py): Builds and trains the AI model from scratch using Transfer Learning.',
    'System 2 — Explainable AI (grad_cam.py): Explains mathematically why the AI made a specific classification decision.',
])

# ─── 2. DATABASE REFERENCE ────────────────────────────────────────────────────
doc.add_page_break()
heading('2. Database Reference & Dataset Structure')
body('Dataset Name: Military Aircraft Detection Dataset')
body('Source: Kaggle — https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset')
body('Author: T Nakamura')
body('Original Scope: The Kaggle dataset encompasses 101 different military aircraft types with bounding box annotations in PASCAL VOC format. We extracted and filtered images for exactly 4 target classes and converted the structure to a Classification format.')
body('Our Dataset Folder Structure:')
code('Military_project_data/\n├── A10/     (Contains A-10 Thunderbolt images)\n├── C130/    (Contains C-130 Hercules images)\n├── F16/     (Contains F-16 Fighting Falcon images)\n└── V22/     (Contains V-22 Osprey images)')
body('Why this structure? Keras image_dataset_from_directory reads folder names as labels automatically — no manual labelling is needed. The function assigns integer labels: A10→0, C130→1, F16→2, V22→3.')

# ─── 3. FILE 1 ────────────────────────────────────────────────────────────────
doc.add_page_break()
heading('3. Training System — project_first_approach.py')
body('This is the main AI training file. Its goals are to load aircraft images, train the AI model, learn aircraft features, and save the trained model to disk.')

heading('3.1 Importing Libraries', level=2)
code('import tensorflow as tf\nfrom tensorflow import keras\nfrom tensorflow.keras.utils import image_dataset_from_directory\nimport matplotlib.pyplot as plt')
bullet([
    'import tensorflow as tf: Loads Google\'s Deep Learning engine. TensorFlow powers all neural network operations — matrix multiplications, GPU acceleration, backpropagation. The alias "tf" shortens all future calls.',
    'from tensorflow import keras: Imports Keras, the high-level API built on TensorFlow. Keras lets us build neural networks by snapping layers together like building blocks instead of writing raw math.',
    'image_dataset_from_directory: A special utility that reads image folders, labels images based on folder names, resizes images, creates batches, and produces optimized TensorFlow Datasets.',
    'matplotlib.pyplot: Used to display training graphs (accuracy curves and loss curves).',
])

heading('3.2 Setting Variables', level=2)
code('BATCH_SIZE = 32\nIMAGE_SIZE = (224, 224)\nDATASET_DIRECTORY = "C:/.../Military_project_data"')
bullet([
    'BATCH_SIZE = 32: Instead of training on all 4,288 images at once, the AI trains in smaller groups of 32. This is faster, uses less RAM, and produces more stable weight updates.',
    'IMAGE_SIZE = (224, 224): All images are forced to 224×224 pixels because EfficientNetB0 was designed and trained for exactly this input size.',
    'DATASET_DIRECTORY: The absolute path pointing to the root folder containing the 4 aircraft subfolders.',
])

heading('3.3 Loading Training & Validation Data', level=2)
code('train_dataset = image_dataset_from_directory(\n    DATASET_DIRECTORY,\n    validation_split=0.2,\n    subset="training",\n    seed=123,\n    image_size=IMAGE_SIZE,\n    batch_size=BATCH_SIZE\n)\nvalidation_dataset = image_dataset_from_directory(\n    DATASET_DIRECTORY,\n    validation_split=0.2,\n    subset="validation",\n    seed=123,\n    image_size=IMAGE_SIZE,\n    batch_size=BATCH_SIZE\n)\nclass_names = train_dataset.class_names')
bullet([
    'validation_split=0.2: 20% of images (1,072) are locked away as the "Final Exam". The AI never trains on these images — they test true generalization ability.',
    'Overfitting: When the AI memorizes training images instead of learning patterns. Example: Training Accuracy=99% but Validation Accuracy=50% means the AI memorized, not learned.',
    'seed=123: Ensures the exact same 80/20 split is produced every run, making results perfectly reproducible.',
    'class_names: Extracts folder names as labels — returns ["A10", "C130", "F16", "V22"].',
])

heading('3.4 Dataset Optimization', level=2)
code('AUTOTUNE = tf.data.AUTOTUNE\ntrain_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)\nvalidation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)')
bullet([
    '.cache(): After the first epoch, stores all decoded images in RAM. Without this, every epoch re-reads and re-decodes images from disk — a massive bottleneck.',
    '.shuffle(1000): Randomizes image order each epoch. Without shuffle, the AI would see "All A-10 then all F-16" in sequence, causing biased weight updates.',
    '.prefetch(AUTOTUNE): While the GPU trains on Batch N, the CPU pre-loads Batch N+1. This is the "Chef and Waiter" optimization — zero GPU idle time.',
    'AUTOTUNE: TensorFlow automatically profiles the system and picks the optimal number of CPU threads for loading.',
])

heading('3.5 Data Augmentation', level=2)
code('data_augmentation = keras.Sequential([\n    keras.layers.RandomFlip("horizontal"),\n    keras.layers.RandomRotation(0.1),\n    keras.layers.RandomZoom(0.1),\n])')
bullet([
    'What is Data Augmentation? It artificially creates modified images during training. Original aircraft image → Flipped → Rotated → Zoomed versions.',
    'Why Important? Without augmentation, the AI only recognizes exact training images. With augmentation, the AI learns real aircraft structure and recognizes them in any field condition.',
    'RandomFlip("horizontal"): 50% chance to mirror each image left↔right. An F-16 flying left is still an F-16.',
    'RandomRotation(0.1): Rotates up to ±36° (10% of 360°). Simulates camera tilt and aircraft banking maneuvers.',
    'RandomZoom(0.1): Zooms in/out up to 10%. Simulates the aircraft being at different distances from the sensor.',
    'These transformations are applied live during training only — the original disk images are never modified.',
])

heading('3.6 Building the AI Brain — EfficientNetB0', level=2)
code('base_model = keras.applications.EfficientNetB0(\n    input_shape=(224, 224, 3),\n    include_top=False,\n    weights="imagenet"\n)\nbase_model.trainable = False')
bullet([
    'EfficientNetB0: A pretrained Convolutional Neural Network (CNN) developed by Google. CNNs are purpose-built for image classification and feature extraction.',
    'Transfer Learning: Instead of training from scratch on our small dataset, we inherit EfficientNet\'s knowledge from 14 million ImageNet images. It already knows edges, textures, shapes, and complex visual patterns.',
    'input_shape=(224, 224, 3): Expects 224×224 pixels in 3 RGB color channels.',
    'include_top=False: Removes the original 1000-category ImageNet classifier. We replace it with our custom 4-class military aircraft classifier.',
    'weights="imagenet": Loads the full pretrained weights (mathematical knowledge) learned from ImageNet.',
    'base_model.trainable = False: Freezes all 4,049,571 EfficientNet parameters. We protect Google\'s learned visual knowledge and only train our custom head.',
])

heading('3.7 Building the Custom Classification Head', level=2)
code('inputs = keras.Input(shape=(224, 224, 3))\nx = data_augmentation(inputs)\nx = keras.applications.efficientnet.preprocess_input(x)\nx = base_model(x, training=False)\nx = keras.layers.GlobalAveragePooling2D()(x)\nx = keras.layers.Dropout(0.2)(x)\noutputs = keras.layers.Dense(len(class_names), activation="softmax")(x)\nmodel = keras.Model(inputs, outputs)')
bullet([
    'keras.Input: Defines the entry point. A Tensor is a multidimensional matrix — image tensor shape: (batch, height, width, channels) e.g., (32, 224, 224, 3).',
    'data_augmentation(inputs): Applies random transformations. During inference (prediction), augmentation is automatically disabled.',
    'preprocess_input(x): Normalizes pixel values from raw [0,255] to the range EfficientNet expects. Without this, EfficientNet would produce garbage results.',
    'base_model(x, training=False): Passes the image through 237 EfficientNet layers. training=False disables Dropout and BatchNorm updates.',
    'What Happens Inside CNN? Early layers detect edges/corners/colors. Middle layers detect wings/cockpit/engines. Deep layers encode the aircraft identity.',
    'GlobalAveragePooling2D: Compresses the (7×7×1280) feature map output into a flat vector of 1280 values. Each value is the average activation of one feature detector.',
    'Dropout(0.2): Randomly disables 20% of the 1280 neurons during each training step. Forces the network to be robust and prevents memorization.',
    'Dense(4, softmax): 4 output neurons — one per aircraft class. Softmax forces all 4 outputs to sum to 1.0 (100% probability). Example: [A10=0.03, C130=0.02, F16=0.92, V22=0.03].',
    'keras.Model(inputs, outputs): Stitches the complete pipeline: Input → Augmentation → Preprocessing → EfficientNet → Pooling → Dropout → Output.',
])

heading('3.8 Model Architecture Summary', level=2)
body('The following is the official model.summary() output from the saved military_aircraft_brain.keras file:')
code('Model: "functional_1"\n+--------------------------------------------------------------------------+\n| Layer (type)                    | Output Shape           |    Param #   |\n|---------------------------------+------------------------+--------------|\n| input_layer (InputLayer)        | (None, 224, 224, 3)    |            0 |\n|---------------------------------+------------------------+--------------|\n| sequential (Sequential)         | (None, 224, 224, 3)    |            0 |\n| [Augmentation: Flip+Rotate+Zoom]|                        |              |\n|---------------------------------+------------------------+--------------|\n| efficientnetb0 (Functional)     | (None, 7, 7, 1280)     |    4,049,571 |\n|---------------------------------+------------------------+--------------|\n| global_average_pooling2d        | (None, 1280)           |            0 |\n| (GlobalAveragePooling2D)        |                        |              |\n|---------------------------------+------------------------+--------------|\n| dropout (Dropout)               | (None, 1280)           |            0 |\n|---------------------------------+------------------------+--------------|\n| dense (Dense)                   | (None, 4)              |        5,124 |\n+--------------------------------------------------------------------------+\n Total params:         4,064,945  (15.51 MB)\n Trainable params:         5,124  (20.02 KB)   ← Our custom head only\n Non-trainable params: 4,049,571  (15.45 MB)   ← Frozen EfficientNet\n Optimizer params:        10,250  (40.04 KB)')
body('Key Insight: Only 5,124 parameters (our Dense layer) are being trained. The other 4,049,571 are frozen EfficientNet weights. We train less than 0.2% of the network but leverage 100% of the knowledge — this is the power of Transfer Learning.')

heading('3.9 Compiling the Model', level=2)
code('model.compile(\n    optimizer=keras.optimizers.Adam(learning_rate=0.001),\n    loss="sparse_categorical_crossentropy",\n    metrics=["accuracy"]\n)')
bullet([
    'Adam Optimizer: Adaptive Moment Estimation. Automatically adjusts the learning rate for each parameter using momentum. Faster and more stable than basic gradient descent.',
    'learning_rate=0.001: The step size for weight updates. Too high = unstable training. Too low = very slow learning.',
    'sparse_categorical_crossentropy: The loss function (teacher\'s red pen). Measures how wrong each prediction is. "Sparse" means labels are integers (0,1,2,3). Heavily penalizes confident wrong answers.',
    'metrics=["accuracy"]: Tracks the percentage of correctly classified images after each epoch. Loss is for the optimizer; accuracy is for human interpretation.',
])

heading('3.10 Training the Model', level=2)
code('history = model.fit(\n    train_dataset,\n    validation_data=validation_dataset,\n    epochs=10\n)\nmodel.save("military_aircraft_brain.keras")')
bullet([
    'EPOCH: One complete pass over all 4,288 training images processed in batches of 32.',
    'For each batch during training: Forward Pass → Compute Loss → Backpropagation → Update Weights.',
    'Backpropagation: Calculates how much each weight contributed to the error and adjusts it using the chain rule of calculus.',
    'model.save(): Serializes the entire model (architecture + weights) to a 15MB .keras file on disk. Can be reloaded instantly without retraining.',
])

# ─── 4. FILE 2 ────────────────────────────────────────────────────────────────
doc.add_page_break()
heading('4. Explainable AI System — grad_cam.py')
body('This file solves the deep learning "Black Box" problem. Grad-CAM (Gradient-weighted Class Activation Mapping) mathematically proves why the AI made a specific classification by generating a thermal attention heatmap over the original aircraft image.')
body('Example: If the AI predicts F-16, Grad-CAM will highlight the cockpit, delta wings, and tail fins — proving the AI is looking at the aircraft, not the background sky.')

heading('4.1 Imports and Setup', level=2)
code('import os, numpy as np, tensorflow as tf, cv2\nimport matplotlib.pyplot as plt\nfrom tensorflow.keras.preprocessing import image\nos.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"')
bullet([
    'NumPy: Handles all array and matrix mathematics.',
    'OpenCV (cv2): Processes images — resizing, color mapping, and blending operations.',
    'TF_CPP_MIN_LOG_LEVEL = "2": Suppresses non-critical TensorFlow hardware warnings.',
])

heading('4.2 Loading Model and Preparing Image', level=2)
code('model = tf.keras.models.load_model("military_aircraft_brain.keras")\nclass_names = ["A10", "C130", "F16", "V22"]\nimg = image.load_img(TARGET_IMAGE_PATH, target_size=(224, 224))\nimg_array = image.img_to_array(img)\nimg_array = tf.expand_dims(img_array, 0)')
bullet([
    'load_model: Loads the trained weights into RAM. The model is instantly ready for prediction without retraining.',
    'img_to_array: Converts the image into a numerical tensor (AI understands numbers, not pictures). Result: shape (224, 224, 3).',
    'tf.expand_dims(img_array, 0): Adds a batch dimension. Model expects (batch, height, width, channels). Converts (224,224,3) → (1,224,224,3).',
])

heading('4.3 Prediction', level=2)
code('preds = model.predict(img_array)\nwinning_index = np.argmax(preds[0])\npredicted_class = class_names[winning_index]')
bullet([
    'model.predict: Runs the image through all 237 layers, producing a probability array e.g., [0.02, 0.01, 0.95, 0.02].',
    'np.argmax: Returns the index of the highest probability. In the example above: returns 2.',
    'class_names[2] = "F16" — The AI has identified this as an F-16 Fighting Falcon.',
])

heading('4.4 GradientTape — Automatic Differentiation', level=2)
code('with tf.GradientTape() as tape:\n    x = img_array\n    for layer in model.layers:\n        if isinstance(layer, tf.keras.layers.InputLayer): continue\n        try:\n            x = layer(x, training=False)\n        except TypeError:\n            x = layer(x)\n        if layer.name == "efficientnetb0":\n            conv_outputs = x\n            tape.watch(conv_outputs)\n    predictions = x\n    loss = predictions[:, winning_index]')
bullet([
    'tf.GradientTape: TensorFlow\'s automatic differentiation engine. It acts like a recorder, logging every mathematical operation.',
    'Manual Forward Pass: We pass the image through each layer manually. This avoids graph connection errors that arise when slicing nested models.',
    'training=False in try/except: Disables augmentation and dropout during the XAI analysis. We don\'t want random transformations while trying to audit the AI.',
    'conv_outputs: We intercept and store the EfficientNet output at shape (1, 7, 7, 1280). This is the AI\'s internal visual representation of the image.',
    'tape.watch(conv_outputs): Instructs the GradientTape to track derivatives for this specific tensor.',
    'loss = predictions[:, winning_index]: Extracts only the confidence score for the predicted class. We ask "why THIS class?" not all classes.',
])

heading('4.5 Computing Gradients and Building the Heatmap', level=2)
code('grads = tape.gradient(loss, conv_outputs)\npooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))\nheatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]\nheatmap = tf.squeeze(heatmap)\nheatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)\nheatmap = heatmap.numpy()')
bullet([
    'tape.gradient(loss, conv_outputs): Computes partial derivatives — how much each of the 7×7×1280 feature values contributed to the winning prediction score.',
    'tf.reduce_mean(grads, axis=(0,1,2)): Performs Global Average Pooling on the gradients. Produces a 1D vector of 1,280 importance weights — one weight per feature detector channel.',
    'conv_outputs[0] @ pooled_grads: Matrix multiplication. Collapses the 1,280 channels into a single (7×7) spatial activation map.',
    'tf.maximum(heatmap, 0): ReLU filter. Removes negative values because negative areas pushed the prediction AWAY from the class. We only care about positive evidence.',
    'Division by reduce_max: Normalizes the heatmap to the [0.0, 1.0] range. Output: a 7×7 NumPy array of importance intensities.',
])

heading('4.6 OpenCV Visual Rendering', level=2)
code('original_img = cv2.resize(cv2.imread(TARGET_IMAGE_PATH), (224, 224))\nheatmap_resized = np.uint8(255 * cv2.resize(heatmap, (224, 224)))\nheatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)\nsuperimposed_img = cv2.addWeighted(heatmap_colored, 0.4, original_img, 0.6, 0)\nplt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))')
bullet([
    'cv2.resize(heatmap, (224,224)): Upscales the 7×7 abstract grid back to 224×224 using bilinear interpolation.',
    'np.uint8(255 * ...): Converts [0.0,1.0] float values into [0,255] integer pixel values.',
    'cv2.applyColorMap(COLORMAP_JET): Maps intensity values to thermal colors. 0 = Dark Blue (cold/ignored area), 255 = Deep Red (hot/high AI focus).',
    'cv2.addWeighted(heatmap, 0.4, original, 0.6): Alpha blending. Merges heatmap at 40% opacity over the original image at 60% opacity.',
    'Final output: A stunning, interpretable image proving the AI focuses on structural aircraft features (wings, fuselage, tail) and ignores the background.',
])

# ─── 5. RESULTS ───────────────────────────────────────────────────────────────
doc.add_page_break()
heading('5. Official Model Metrics & Results')
body('The following metrics were obtained by running the evaluation script (get_metrics.py) on the unseen 20% validation set — 1,072 images the AI had never seen during training.')
code('========================================\nOFFICIAL MODEL METRICS\n========================================\nValidation Accuracy : 88.34%\nValidation Loss     : 0.3382\nTotal Evaluated     : 1,072 images\nBatches Evaluated   : 34 batches\n========================================')
body('Metric Explanations:')
bullet([
    'Validation Accuracy (88.34%): Out of 1,072 unseen test images, the AI correctly classified 947 aircraft. This proves the model generalizes well to new data.',
    'Validation Loss (0.3382): The average error across all predictions. A value below 0.5 indicates the model is confident and accurate.',
    'These results were achieved with only 5,124 trainable parameters, proving the immense power of Transfer Learning.',
])

# ─── 6. WEB DASHBOARD ────────────────────────────────────────────────────────
doc.add_page_break()
heading('6. Tactical Web Radar Dashboard (server.py + index.html)')
body('Beyond the training and XAI scripts, the project also delivers a full-stack real-time web application.')

heading('6.1 Flask Backend (server.py)', level=2)
bullet([
    'Framework: Flask REST API that loads the AI model and handles POST requests containing aircraft images.',
    'Endpoint /analyze: Accepts an image file, runs the full inference pipeline (predict + Grad-CAM), and returns results as JSON.',
    'Integrated Tactical Database: A Python dictionary containing deep intelligence on each aircraft type (Name, Country, Role, Speed, Historical Details).',
    'Base64 Encoding: The Grad-CAM heatmap image is encoded to base64 and sent directly in the JSON response for immediate display in the browser.',
])

heading('6.2 Web Interface (index.html)', level=2)
bullet([
    'Design: Dark-themed sci-fi aesthetic with Neon Blue and Green colors using CSS variables.',
    'Radar Animation: A CSS-animated spinning radar sweep indicating the AI is processing the uploaded image.',
    'Laser Scan Effect: A simulated scanning laser beam animation sweeps over images as they load.',
    'Live Confidence Bar: An animated progress bar fills to the exact confidence percentage returned by the AI.',
    'Intelligence Report Panel: Displays the classified aircraft name, country of origin, tactical role, and speed.',
    'Dual Image Grid: Shows the raw uploaded image alongside the Grad-CAM thermal heatmap side-by-side.',
])

# ─── 7. CONCLUSION ───────────────────────────────────────────────────────────
doc.add_page_break()
heading('7. Conclusion')
body(
    'The Military Aircraft Classification AI project successfully demonstrates a complete, professional-grade deep learning pipeline from raw dataset to real-time web deployment. '
    'By leveraging Transfer Learning with EfficientNetB0, the system achieves 88.34% accuracy on unseen validation data using only 5,124 trainable parameters — a testament to the power of pre-trained knowledge reuse.\n\n'
    'Data Augmentation and Dropout layers ensured the model generalizes to real-world conditions rather than memorizing training images. '
    'The Grad-CAM Explainable AI component elevates the project from a simple prediction script to an auditable, interpretable system — proving the AI focuses on structurally meaningful aircraft features.\n\n'
    'The full-stack Flask + HTML dashboard provides an interactive, production-ready interface for field testing, making this project a complete end-to-end AI system.'
)

heading('Summary of Key Metrics', level=2)
bullet([
    'Final Validation Accuracy: 88.34%',
    'Final Validation Loss: 0.3382',
    'Total Model Parameters: 4,064,945 (15.51 MB)',
    'Trainable Parameters: 5,124 (20.02 KB)',
    'Non-Trainable Parameters: 4,049,571 (15.45 MB)',
    'Training Images: 4,288',
    'Validation Images: 1,072',
    'Training Epochs: 10',
    'Batch Size: 32',
    'Base Model: EfficientNetB0 (pre-trained on ImageNet)',
])

doc.save('Military_Aircraft_Full_Report.docx')
print("Report generated: Military_Aircraft_Full_Report.docx")

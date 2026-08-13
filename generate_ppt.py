import collections 
import collections.abc
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def set_background(slide):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor(12, 18, 34)

    def create_title_slide(title_text, subtitle_text):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        set_background(slide)
        
        txBox = slide.shapes.add_textbox(Inches(1), Inches(2.5), Inches(11.333), Inches(1.5))
        p = txBox.text_frame.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(54)
        p.font.bold = True
        p.font.color.rgb = RGBColor(0, 243, 255)
        p.alignment = PP_ALIGN.CENTER
        
        txBox2 = slide.shapes.add_textbox(Inches(1), Inches(4), Inches(11.333), Inches(1))
        p2 = txBox2.text_frame.paragraphs[0]
        p2.text = subtitle_text
        p2.font.size = Pt(28)
        p2.font.color.rgb = RGBColor(0, 255, 102)
        p2.alignment = PP_ALIGN.CENTER
        
        return slide

    def create_content_slide(title_text, bullet_points, code_text=None):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        set_background(slide)
        
        # Title
        txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.333), Inches(1))
        p = txBox.text_frame.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(36)
        p.font.bold = True
        p.font.color.rgb = RGBColor(0, 243, 255)
        
        # Line
        line = slide.shapes.add_shape(1, Inches(0.5), Inches(1.2), Inches(12.333), Inches(0.02))
        line.fill.solid()
        line.fill.fore_color.rgb = RGBColor(0, 243, 255)
        line.line.color.rgb = RGBColor(0, 243, 255)

        content_width = Inches(12.333) if not code_text else Inches(6.0)
        
        txBox_content = slide.shapes.add_textbox(Inches(0.5), Inches(1.5), content_width, Inches(5.5))
        tf_content = txBox_content.text_frame
        tf_content.word_wrap = True
        
        for i, point in enumerate(bullet_points):
            p = tf_content.paragraphs[0] if i == 0 else tf_content.add_paragraph()
            p.text = "• " + point if not point.startswith("  ") else point
            p.font.size = Pt(20)
            p.font.color.rgb = RGBColor(226, 232, 240)
            p.space_after = Pt(10)
            
        if code_text:
            code_bg = slide.shapes.add_shape(1, Inches(6.8), Inches(1.5), Inches(6.0), Inches(5.5))
            code_bg.fill.solid()
            code_bg.fill.fore_color.rgb = RGBColor(20, 25, 40)
            code_bg.line.color.rgb = RGBColor(0, 255, 102)
            
            txBox_code = slide.shapes.add_textbox(Inches(6.9), Inches(1.6), Inches(5.8), Inches(5.3))
            tf_code = txBox_code.text_frame
            tf_code.word_wrap = True
            
            p_code = tf_code.paragraphs[0]
            p_code.text = code_text
            p_code.font.size = Pt(14)
            p_code.font.name = 'Courier New'
            p_code.font.color.rgb = RGBColor(200, 255, 200)

    # =========================================================
    # SLIDE DATA
    # =========================================================
    
    create_title_slide("Military Aircraft Classification AI", "Comprehensive Professional System Review & Code Breakdown")

    slides = [
        {
            "title": "The Two Major Systems",
            "bullets": [
                "Your project is divided into two major components that form a complete AI pipeline:",
                "1. Training System -> project_first_approach.py",
                "   Builds and trains the AI model.",
                "2. Explainable AI System (Grad-CAM) -> grad_cam.py",
                "   Explains why the AI predicted a certain aircraft."
            ],
            "code": "Dataset Images\n      ↓\nTraining & Learning\n      ↓\nSaved AI Model\n      ↓\nPrediction\n      ↓\nGrad-CAM Visualization\n      ↓\nAI Explanation"
        },
        {
            "title": "FILE 1 — project_first_approach.py",
            "bullets": [
                "This is the main AI training file.",
                "The primary goals of this file are:",
                "  • Load aircraft images from the dataset",
                "  • Train an AI model using Deep Learning",
                "  • Learn specific aircraft features (wings, engines, fuselage)",
                "  • Save the trained model for future operational use"
            ],
            "code": None
        },
        {
            "title": "1. Importing Libraries",
            "bullets": [
                "TensorFlow: A deep learning framework developed by Google used for Neural Networks, AI, Computer Vision, and Image Classification.",
                "Line 1 (import tensorflow as tf): Imports TensorFlow and renames it as 'tf' (an alias).",
                "Line 2 (from tensorflow import keras): Imports Keras, a high-level API used to build neural networks easily (provides Layers, Models, Optimizers).",
                "Line 4 (import matplotlib.pyplot as plt): Imports plotting library for displaying images, graphs, accuracy curves, and loss curves."
            ],
            "code": "import tensorflow as tf \nfrom tensorflow import keras \nfrom tensorflow.keras.utils import image_dataset_from_directory\nimport matplotlib.pyplot as plt"
        },
        {
            "title": "image_dataset_from_directory",
            "bullets": [
                "This function is a special utility that automatically:",
                "  • Reads image folders",
                "  • Labels images based on folder names",
                "  • Converts them into datasets",
                "Example Folder Structure:",
                "  Military_project_data/",
                "    ├── F16/ (img1.jpg, img2.jpg)",
                "    ├── C130/",
                "The function automatically assigns integer labels: A10->0, C130->1, F16->2, V22->3"
            ],
            "code": "Military_project_data/\n│\n├── F16/\n│     ├── img1.jpg\n│     ├── img2.jpg\n│\n├── C130/\n│     ├── img1.jpg\n│\n├── A10/\n│\n└── V22/"
        },
        {
            "title": "2. Setting Variables (Batches & Image Size)",
            "bullets": [
                "What is a Batch? Instead of training on 1000 images at once, the AI trains in smaller groups (32 images).",
                "Why batches? It is faster, uses less memory, provides more stable learning, and improves GPU performance.",
                "IMAGE_SIZE = (224, 224): All images become 224 pixels x 224 pixels.",
                "Why 224x224? Because the EfficientNet architecture expects exactly this size to function.",
                "DATASET_DIRECTORY: The absolute path of your aircraft dataset."
            ],
            "code": "BATCH_SIZE = 32\nIMAGE_SIZE = (224, 224)\nDATASET_DIRECTORY = \"C:/.../Military_project_data\""
        },
        {
            "title": "3. Loading Training Data",
            "bullets": [
                "validation_split=0.2: Means 20% validation, 80% training.",
                "Why Validation? Training data teaches the AI. Validation data tests the AI. This helps detect Overfitting.",
                "Overfitting: When AI memorizes training images instead of learning patterns (e.g., Training Accuracy = 99%, Validation = 50%).",
                "subset='training': Tells TensorFlow to use ONLY the training portion.",
                "seed=123: Controls random splitting, ensuring the exact same train/validation split every run."
            ],
            "code": "train_dataset = image_dataset_from_directory(\n    DATASET_DIRECTORY,\n    validation_split=0.2,\n    subset=\"training\",\n    seed=123,\n    image_size=IMAGE_SIZE,\n    batch_size=BATCH_SIZE\n)"
        },
        {
            "title": "4 & 5. Validation Dataset & Class Names",
            "bullets": [
                "Validation Dataset: Identical to training, but subset='validation'. Loads the 20% validation images.",
                "Class Names: Extracts folder names: ['A10', 'C130', 'F16', 'V22'].",
                "Why Important? These names represent output classes. Later, prediction = 2 becomes F16."
            ],
            "code": "validation_dataset = image_dataset_from_directory(\n    DATASET_DIRECTORY,\n    validation_split=0.2,\n    subset=\"validation\",\n    seed=123,\n    image_size=IMAGE_SIZE,\n    batch_size=BATCH_SIZE\n)\n\nclass_names = train_dataset.class_names"
        },
        {
            "title": "6. Dataset Optimization",
            "bullets": [
                "AUTOTUNE: TensorFlow automatically optimizes loading speed.",
                "CACHE: Stores dataset in memory after first load. Result: Faster training.",
                "SHUFFLE: Randomizes image order. Without shuffle, AI learns 'All F16 first, All C130 later', which is bad for learning.",
                "PREFETCH: Loads next batch while GPU trains current batch. Vastly improves speed."
            ],
            "code": "AUTOTUNE = tf.data.AUTOTUNE\n\ntrain_dataset = train_dataset.cache()\\\n    .shuffle(1000)\\\n    .prefetch(buffer_size=AUTOTUNE)\n\nvalidation_dataset = validation_dataset.cache()\\\n    .prefetch(buffer_size=AUTOTUNE)"
        },
        {
            "title": "7. Data Augmentation (The Concept)",
            "bullets": [
                "What is Data Augmentation? Artificially creates modified images.",
                "Example Pipeline: Original Aircraft -> Flipped -> Rotated -> Zoomed.",
                "Why Important? Helps AI generalize.",
                "Without augmentation: AI only recognizes exact training images.",
                "With augmentation: AI recognizes aircraft in dynamic, real-world conditions.",
                "Sequential(): A pipeline of layers executed in strict order."
            ],
            "code": "data_augmentation = keras.Sequential([\n    keras.layers.RandomFlip(\"horizontal\"),\n    keras.layers.RandomRotation(0.1),\n    keras.layers.RandomZoom(0.1),\n])"
        },
        {
            "title": "8. Building the AI Brain (EfficientNet)",
            "bullets": [
                "What is EfficientNetB0? A pretrained Convolutional Neural Network (CNN) used for image classification and feature extraction.",
                "Why EfficientNet? It is accurate, fast, lightweight, and efficient.",
                "What is Transfer Learning? Instead of training from scratch, use already-trained knowledge. EfficientNet learned edges, textures, and shapes from millions of ImageNet images.",
                "include_top=False: Removes original classifier layer to replace it with our military classifier.",
                "weights='imagenet': Loads pretrained ImageNet weights."
            ],
            "code": "base_model = keras.applications.EfficientNetB0(\n    input_shape = (224, 224, 3),\n    include_top = False,\n    weights='imagenet' \n)\n\nbase_model.trainable = False"
        },
        {
            "title": "9, 10, 11. Input, Augmentation & Preprocessing",
            "bullets": [
                "inputs = keras.Input: Defines input tensor. A Tensor is a multidimensional matrix (batch, height, width, channels) e.g., (32, 224, 224, 3).",
                "x = data_augmentation(inputs): Applies random transformations live.",
                "preprocess_input(x): EfficientNet expects normalized values. Raw pixel range is 0->255. Preprocessing scales values properly."
            ],
            "code": "inputs = keras.Input(shape=(224, 224, 3))\n\nx = data_augmentation(inputs)\n\nx = keras.applications.efficientnet.preprocess_input(x)"
        },
        {
            "title": "12. Feature Extraction (Inside the CNN)",
            "bullets": [
                "x = base_model(x, training=False): Passes images through EfficientNet.",
                "What Happens Inside CNN?",
                "  • Early Layers: Detects edges, corners, colors.",
                "  • Middle Layers: Detects wings, cockpit, engines.",
                "  • Deep Layers: Detects overall aircraft identity.",
                "training=False: Disables dropout and batch normalization updates. Extremely important during transfer learning."
            ],
            "code": "x = base_model(x, training=False)"
        },
        {
            "title": "13 & 14. Global Average Pooling & Dropout",
            "bullets": [
                "What is Pooling? Reduces spatial dimensions. Converts feature maps into feature vectors.",
                "Example: Before pooling shape is 7x7x1280. After pooling it becomes 1280.",
                "Why Useful? Reduces parameters, prevents overfitting, keeps important features.",
                "What is Dropout? Randomly disables neurons during training (e.g., 0.2 = 20% neurons disabled).",
                "Why? Prevents memorization and greatly improves generalization."
            ],
            "code": "x = keras.layers.GlobalAveragePooling2D()(x)\n\nx = keras.layers.Dropout(0.2)(x)"
        },
        {
            "title": "15, 16, 17. Output Layer & Model Creation",
            "bullets": [
                "Dense Layer: A fully connected neural layer.",
                "len(class_names): Number of aircraft classes (4).",
                "Softmax: Converts outputs into probabilities (e.g., F16=0.92, A10=0.03, Total=1.00).",
                "keras.Model(inputs, outputs): Connects Input -> CNN -> Output.",
                "model.summary(): Displays layers, parameters, and shapes."
            ],
            "code": "outputs = keras.layers.Dense(\n    len(class_names), \n    activation='softmax'\n)(x)\n\nmodel = keras.Model(inputs, outputs)\n\nmodel.summary()"
        },
        {
            "title": "18. Compiling the Model",
            "bullets": [
                "Adam Optimizer: Controls learning updates.",
                "Learning Rate (0.001): Controls update step size. Too high = unstable, too low = slow learning.",
                "Loss Function (sparse_categorical_crossentropy): Measures prediction error. Used for multiclass classification with integer labels.",
                "Metrics (accuracy): Measures percentage of correct predictions."
            ],
            "code": "model.compile(\n    optimizer=keras.optimizers.Adam(\n        learning_rate = 0.001\n    ),\n    loss='sparse_categorical_crossentropy',\n    metrics=['accuracy']\n)"
        },
        {
            "title": "19 & 20. Training & Saving the Model",
            "bullets": [
                "EPOCH: One complete pass over all training images.",
                "What Happens During Training? For each batch:",
                "  Forward Pass -> Prediction -> Loss Calculation -> Backpropagation -> Weight Updates",
                "model.save('military_aircraft_brain.keras'): Saves trained AI.",
                "Saved model is later loaded for predictions and Grad-CAM."
            ],
            "code": "history = model.fit(\n    train_dataset,\n    validation_data=validation_dataset,\n    epochs=EPOCHS\n)\n\nmodel.save('military_aircraft_brain.keras')"
        },
        {
            "title": "FILE 2 — grad_cam.py (Explainable AI)",
            "bullets": [
                "This file explains WHY the AI made a prediction.",
                "This field of study is called Explainable AI (XAI).",
                "What is Grad-CAM? Gradient-weighted Class Activation Mapping.",
                "It shows which image regions influenced the AI decision.",
                "Example: If AI predicts F16, Grad-CAM highlights the cockpit, wings, tail, and engines."
            ],
            "code": None
        },
        {
            "title": "1 & 2. Imports & Warnings (Grad-CAM)",
            "bullets": [
                "NumPy: Handles arrays and matrix math.",
                "OpenCV (cv2): Processes images. Used for resizing, coloring, and blending.",
                "matplotlib: Displays the final visual.",
                "os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2': Hides unnecessary TensorFlow warnings."
            ],
            "code": "import os\nimport numpy as np\nimport tensorflow as tf\nimport cv2\nimport matplotlib.pyplot as plt\nfrom tensorflow.keras.preprocessing import image\n\nos.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'"
        },
        {
            "title": "3, 4, 5, 6, 7. Load Model & Image Prep",
            "bullets": [
                "Load Model: Loads trained aircraft classifier.",
                "Load Image: Loads and resizes image to 224x224.",
                "Image to Array: Converts image into a numerical tensor (AI understands numbers, not pictures).",
                "Add Batch Dimension: Converts (224,224,3) into (1,224,224,3) because the model expects a batch dimension."
            ],
            "code": "model = tf.keras.models.load_model('...keras')\nclass_names = ['A10', 'C130', 'F16', 'V22']\n\nimg = image.load_img(TARGET, target_size=(224, 224))\nimg_array = image.img_to_array(img)\nimg_array = tf.expand_dims(img_array, 0)"
        },
        {
            "title": "8 & 9. Prediction & GradientTape",
            "bullets": [
                "Prediction: Produces probability vector. ARGMAX gets highest probability index (e.g., [0.01, 0.02, 0.95, 0.02] returns 2).",
                "What is GradientTape? TensorFlow's automatic differentiation engine. It records mathematical operations.",
                "Used to compute Gradients (derivatives). Gradients show which pixels affected the prediction most."
            ],
            "code": "preds = model.predict(img_array)\nwinning_index = np.argmax(preds[0])\n\nwith tf.GradientTape() as tape:\n    # Operations recorded here\n    pass"
        },
        {
            "title": "9. Forward Pass & Feature Maps",
            "bullets": [
                "Forward Pass: Passes image layer-by-layer manually to avoid graph connection issues and capture intermediate outputs.",
                "Input Layer Check: Skips placeholder input layer.",
                "Try/Except: Some layers accept training=False, others do not. This prevents crashes.",
                "Capture Convolution Outputs: Stores feature maps (internal visual representations learned by CNN)."
            ],
            "code": "for layer in model.layers:\n    if isinstance(layer, tf.keras.layers.InputLayer):\n        continue\n    try:\n        x = layer(x, training=False)\n    except TypeError:\n        x = layer(x)\n        \n    if layer.name == 'efficientnetb0':\n        conv_outputs = x\n        tape.watch(conv_outputs)"
        },
        {
            "title": "9. Compute Gradients & Heatmap",
            "bullets": [
                "LOSS: Selects score of predicted class only. Grad-CAM focuses on 'Why THIS class?'.",
                "Compute Gradients: Computes derivatives (how much each feature influenced prediction).",
                "Global Average of Gradients: Compresses gradients into importance weights.",
                "Heatmap Creation: Feature maps × importance weights produces activation map.",
                "ReLU-like Filtering: tf.maximum(0) removes negative values because negative regions reduce confidence."
            ],
            "code": "loss = predictions[:, winning_index]\ngrads = tape.gradient(loss, conv_outputs)\n\npooled_grads = tf.reduce_mean(grads, axis=(0,1,2))\nheatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]\n\nheatmap = tf.squeeze(heatmap)\nheatmap = tf.maximum(heatmap, 0)\nheatmap = heatmap / tf.math.reduce_max(heatmap)"
        },
        {
            "title": "10. Drawing the Result (OpenCV)",
            "bullets": [
                "Read Image: Reads original image using OpenCV and resizes to 224x224.",
                "Color Heatmap: Transforms grayscale activation into thermal colors using JET Colormap (Blue = low, Red = high).",
                "Blending: Combines Original Image + Heatmap using cv2.addWeighted.",
                "Alpha (0.4): Controls heatmap transparency.",
                "Display: plt.imshow displays final Grad-CAM explanation."
            ],
            "code": "original_img = cv2.imread(TARGET_IMAGE_PATH)\noriginal_img = cv2.resize(original_img, (224, 224))\n\nheatmap_colored = cv2.applyColorMap(\n    heatmap_resized, cv2.COLORMAP_JET\n)\n\nsuperimposed_img = cv2.addWeighted(\n    heatmap_colored, 0.4, original_img, 0.6, 0\n)\nplt.imshow(superimposed_img)"
        },
        {
            "title": "Final Project Pipeline",
            "bullets": [
                "1. Aircraft Dataset",
                "2. Data Augmentation",
                "3. EfficientNetB0 (Feature Extraction)",
                "4. Classification Head",
                "5. Training & Saved Model",
                "6. Prediction",
                "7. Gradients Calculation",
                "8. Grad-CAM Heatmap",
                "9. Explainable AI"
            ],
            "code": None
        },
        {
            "title": "Important AI Concepts Used in Project",
            "bullets": [
                "CNN: Extract visual features.",
                "Transfer Learning: Use pretrained knowledge.",
                "EfficientNet: Powerful image classifier.",
                "Data Augmentation: Improve generalization.",
                "Dropout: Prevent overfitting.",
                "Softmax: Convert outputs to probabilities.",
                "Adam Optimizer: Train efficiently.",
                "Backpropagation: Update weights.",
                "GradientTape: Compute gradients.",
                "Grad-CAM: Visualize AI attention.",
                "Feature Maps: Internal CNN visual patterns."
            ],
            "code": None
        }
    ]

    for slide_info in slides:
        create_content_slide(slide_info["title"], slide_info["bullets"], slide_info["code"])

    prs.save("Military_Aircraft_Classification_AI_Full.pptx")
    print("Successfully generated Military_Aircraft_Classification_AI_Full.pptx")

if __name__ == '__main__':
    create_presentation()

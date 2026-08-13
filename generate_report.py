from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_report():
    doc = Document()

    # --- STYLE CONFIGURATION ---
    # Title Style
    styles = doc.styles
    title_style = styles['Title']
    title_style.font.name = 'Arial'
    title_style.font.size = Pt(26)
    title_style.font.bold = True
    title_style.font.color.rgb = RGBColor(0, 51, 102)

    # Heading 1 Style
    h1_style = styles['Heading 1']
    h1_style.font.name = 'Arial'
    h1_style.font.size = Pt(18)
    h1_style.font.bold = True
    h1_style.font.color.rgb = RGBColor(0, 76, 153)

    # Heading 2 Style
    h2_style = styles['Heading 2']
    h2_style.font.name = 'Arial'
    h2_style.font.size = Pt(14)
    h2_style.font.bold = True
    h2_style.font.color.rgb = RGBColor(0, 102, 204)

    # Normal Text Style
    normal_style = styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)

    # --- COVER PAGE ---
    title = doc.add_paragraph('MILITARY AIRCRAFT CLASSIFICATION AI', style='Title')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph('Comprehensive Final Project Report')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(16)
    subtitle.runs[0].font.italic = True
    
    doc.add_paragraph('\n\n\n')
    info = doc.add_paragraph('Complete System Architecture, Code Explanation, and Metrics Analysis')
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_page_break()

    # --- INTRODUCTION ---
    doc.add_heading('1. Project Overview', level=1)
    doc.add_paragraph(
        "This project implements a complete, end-to-end Deep Learning pipeline to classify images of military aircraft "
        "into four distinct categories: A-10, C-130, F-16, and V-22.\n\n"
        "The project is divided into two major systems:\n"
        "1. Training System (project_first_approach.py): Builds and trains the AI model.\n"
        "2. Explainable AI System (grad_cam.py): Explains mathematically why the AI predicted a certain aircraft.\n\n"
        "Together, these two files create a complete enterprise-grade AI pipeline."
    )

    p = doc.add_paragraph()
    run = p.add_run("Pipeline Flow:\nDataset Images -> Training & Learning -> Saved AI Model -> Prediction -> Grad-CAM Visualization -> AI Explanation")
    run.font.name = 'Courier New'

    # --- DATASET ---
    doc.add_heading('2. Database Reference', level=1)
    doc.add_paragraph(
        "Source: Kaggle 'Military Aircraft Detection Dataset' by T Nakamura.\n"
        "Original Scope: The original dataset encompasses 101 different military aircraft types with complex bounding box annotations.\n"
        "Our Utilization: Extracted and filtered specifically for high-precision fine-grained detection of our 4 target classes. "
        "The structure was transformed into a pure 'Classification Folder' structure to allow Keras to automatically map labels based on directory structures."
    )

    # --- FILE 1 EXPLANATION ---
    doc.add_page_break()
    doc.add_heading('3. Training System Breakdown (project_first_approach.py)', level=1)
    doc.add_paragraph("This is the main AI training file. Its primary goals are to load images, train the AI model, learn aircraft features, and save the model.")

    doc.add_heading('3.1 Importing Libraries', level=2)
    doc.add_paragraph(
        "TensorFlow is a deep learning framework developed by Google used for Neural Networks, Computer Vision, and Image Classification.\n"
        "• import tensorflow as tf: Imports TensorFlow and renames it as an alias.\n"
        "• from tensorflow import keras: Imports Keras, a high-level API used to build neural networks easily.\n"
        "• image_dataset_from_directory: A special utility that automatically reads folders, labels images, and converts them into optimized datasets.\n"
        "• matplotlib.pyplot: Imports plotting library for graphs and curves."
    )

    doc.add_heading('3.2 Setting Variables & Loading Data', level=2)
    doc.add_paragraph(
        "• BATCH_SIZE = 32: The AI trains in smaller groups (batches) of 32 instead of thousands at once for speed and stability.\n"
        "• IMAGE_SIZE = (224, 224): All images are forced to 224x224 pixels because the EfficientNet architecture expects this specific size.\n"
        "• validation_split = 0.2: 20% of the images are locked away as validation, 80% for training. Training data teaches the AI, validation data tests the AI to detect 'Overfitting'.\n"
        "• Overfitting: When the AI memorizes training images instead of learning actual patterns."
    )

    doc.add_heading('3.3 Dataset Optimization & Augmentation', level=2)
    doc.add_paragraph(
        "• AUTOTUNE & Prefetch: Loads the next batch while the GPU trains the current batch, drastically improving speed.\n"
        "• Data Augmentation: Artificially creates modified images (Flips, Rotations, Zooms) live during training. This helps the AI generalize and recognize aircraft in dynamic, real-world conditions instead of just memorizing the exact training photos."
    )

    doc.add_heading('3.4 Building the AI Brain (EfficientNetB0)', level=2)
    doc.add_paragraph(
        "• EfficientNetB0 is a highly accurate, fast, pretrained Convolutional Neural Network (CNN).\n"
        "• Transfer Learning: Instead of training from scratch, we use already-trained knowledge. EfficientNet learned edges, textures, and shapes from millions of ImageNet images.\n"
        "• base_model.trainable = False: We freeze the pretrained weights because they are already powerful. We only train our custom classification head."
    )

    doc.add_heading('3.5 Feature Extraction & Output Layers', level=2)
    doc.add_paragraph(
        "• Feature Extraction: Early layers detect edges/colors. Middle layers detect wings/engines. Deep layers detect the aircraft identity.\n"
        "• Global Average Pooling: Reduces spatial dimensions. Converts massive feature maps (7x7x1280) into a clean feature vector (1280).\n"
        "• Dropout (0.2): Randomly disables 20% of neurons during training to prevent memorization.\n"
        "• Dense & Softmax: Fully connected layer that converts outputs into exactly 4 probabilities (e.g., F16 = 92%)."
    )

    doc.add_heading('3.6 Compiling & Training', level=2)
    doc.add_paragraph(
        "• Optimizer (Adam): Controls learning updates dynamically.\n"
        "• Loss Function (sparse_categorical_crossentropy): Measures prediction error and acts as the teacher penalizing wrong answers.\n"
        "• Epoch: One complete pass over all training images.\n"
        "• During training, for each batch: Forward Pass -> Prediction -> Loss -> Backpropagation -> Weight Updates."
    )

    # --- FILE 2 EXPLANATION ---
    doc.add_page_break()
    doc.add_heading('4. Explainable AI System (grad_cam.py)', level=1)
    doc.add_paragraph(
        "This file explains WHY the AI made a prediction, solving the deep learning 'Black Box' problem. "
        "Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the exact image regions (like cockpit, wings, or engines) that influenced the AI's decision."
    )

    doc.add_heading('4.1 Image Prep & GradientTape', level=2)
    doc.add_paragraph(
        "• The image is converted into a numerical tensor (batch of 1) because AI understands numbers, not pictures.\n"
        "• tf.GradientTape(): TensorFlow's automatic differentiation engine. It records mathematical operations to compute Gradients (derivatives). "
        "Gradients show mathematically which pixels affected the prediction the most."
    )

    doc.add_heading('4.2 Forward Pass & Heatmap Creation', level=2)
    doc.add_paragraph(
        "• Forward Pass: The image is manually passed layer-by-layer to capture intermediate 'Feature Maps' (internal visual representations learned by the CNN).\n"
        "• Heatmap Creation: Feature maps are multiplied by importance weights. A ReLU filter (tf.maximum) removes negative values because we only want to see positive influences.\n"
        "• Drawing Result: OpenCV (cv2) applies the JET Colormap to turn the grayscale map into a thermal image, and blends it over the original image using Alpha transparency."
    )

    # --- METRICS & RESULTS ---
    doc.add_page_break()
    doc.add_heading('5. Official Model Metrics & Results', level=1)
    doc.add_paragraph("After running the get_metrics.py evaluation script on the unseen 20% validation dataset (1,072 images), the model achieved the following performance metrics:")
    
    p2 = doc.add_paragraph()
    run2 = p2.add_run("\n========================================\n📊 OFFICIAL MODEL METRICS\n========================================\nValidation Accuracy : 88.34%\nValidation Loss     : 0.3382\n========================================\n")
    run2.font.name = 'Courier New'
    run2.font.bold = True

    doc.add_paragraph(
        "Conclusion: An accuracy of 88.34% proves that the Transfer Learning architecture, paired with aggressive Data Augmentation and Dropout layers, successfully created a highly robust Military Aircraft Classifier that generalizes excellently to new, unseen field data."
    )

    doc.save('Military_Aircraft_Classification_Final_Report.docx')
    print("Report generated successfully.")

if __name__ == '__main__':
    create_report()

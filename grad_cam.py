# ==========================================
# STEP 8: GRAD-CAM EXPLAINABLE AI
# ==========================================
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image



print("Initializing Grad-CAM Systems...")

# 1. Load the Model and Image
model = tf.keras.models.load_model('military_aircraft_brain.keras')
class_names = ['A10', 'C130', 'F16', 'V22'] 

# UPDATE THIS PATH to a cool image from your dataset!
TARGET_IMAGE_PATH = "C:/college/4th year/second term/Image processing/Our_project/egyptian_F16.jpg"

# 2. Prepare the Image
img = image.load_img(TARGET_IMAGE_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = tf.expand_dims(img_array, 0) 

# Make the initial prediction to find out what the AI thinks it is
preds = model.predict(img_array)   #[ , , , ]
winning_index = np.argmax(preds[0])
predicted_class = class_names[winning_index]
print(f"AI Predicts: {predicted_class} ({preds[0][winning_index]*100:.2f}% confidence)")

# ==========================================
# 3. THE GRAD-CAM MATH
# ==========================================
# We use tf.GradientTape as the AI's internal notepad to record its math.
# We manually pass the image through each layer to avoid complex graph connection errors.
with tf.GradientTape() as tape:
    x = img_array
    for layer in model.layers:
        # Skip the input placeholder
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
            
        # Forward pass through the layer (turn off dropout/augmentation)
        try:
            x = layer(x, training=False)
        except TypeError:
            x = layer(x)
            
        # When we hit the brain, save its output and tell the tape to watch it!
        if layer.name == 'efficientnetb0':
            conv_outputs = x
            tape.watch(conv_outputs)
            
    predictions = x
    # We only care about the math that leads to the winning prediction
    loss = predictions[:, winning_index] 

# Calculate the gradients (derivatives) of the winning class compared to the visual features
grads = tape.gradient(loss, conv_outputs)

# Squash the gradients down to get the "weight" of each visual feature
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# Multiply the visual features by their weights to create the heatmap
heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

# Strip away negative values (we only care about what positively influenced the AI)
heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
heatmap = heatmap.numpy()

# ==========================================
# 4. DRAWING THE RESULT
# ==========================================
print("Generating Heatmap Overlay...")

# Read the original image using OpenCV
original_img = cv2.imread(TARGET_IMAGE_PATH)
original_img = cv2.resize(original_img, (224, 224))

# Convert the mathematical heatmap into a colorful thermal image
heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
heatmap_resized = np.uint8(255 * heatmap_resized)
heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

# Blend the thermal image with the original image
alpha = 0.4 # How transparent the heatmap is
superimposed_img = cv2.addWeighted(heatmap_colored, alpha, original_img, 1 - alpha, 0)

# Display the final image using Matplotlib
plt.figure(figsize=(8, 8))
plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
plt.title(f"Grad-CAM Explanation: {predicted_class}")
plt.axis('off')
plt.show()
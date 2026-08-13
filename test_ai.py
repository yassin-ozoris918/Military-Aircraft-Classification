import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image


# Load the saved brain 
model = tf.keras.models.load_model('military_aircraft_brain.keras')

# Our classes

class_names = ['A10', 'C130', 'F16', 'V22']

# Pick a target image 
TARGET_IMAGE_PATH = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data/C130/0a317b1280597e9e84d2891ee88a8bb2_1.jpg"

print("Analyzing the image...")

# Prepare image for AI
img = image.load_img(TARGET_IMAGE_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)

img_array = tf.expand_dims(img_array, 0)

# Make the prediction 
predictions = model.predict(img_array)
probabilities = predictions[0]


# Find the final answer
winning_index = np.argmax(probabilities)
predicted_aircraft = class_names[winning_index]
confidence = probabilities[winning_index] * 100

# 6. Print the Intelligence Report
print("\n" + "="*40)
print("🎯 INTELLIGENCE REPORT")
print("="*40)
print(f"Target Classification : {predicted_aircraft}")
print(f"AI Confidence Score   : {confidence:.2f}%\n")

print("Full Probability Breakdown:")
for i in range(len(class_names)):
    print(f"- {class_names[i]}: {probabilities[i] * 100:.2f}%")
print("="*40)
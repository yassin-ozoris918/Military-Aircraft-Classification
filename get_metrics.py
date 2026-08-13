import os
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

# Suppress terminal hardware warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Initializing Metric Retrieval System...\n")

# ==========================================
# 1. LOAD THE DATA
# ==========================================
# We must use the exact same settings we used during training
BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)
DATASET_DIRECTORY = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data" 

print("Fetching Validation Data (The Final Exam)...")
validation_dataset = image_dataset_from_directory(
    DATASET_DIRECTORY,
    validation_split=0.2, 
    subset="validation",  
    seed=123,             
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Optimize for speed
AUTOTUNE = tf.data.AUTOTUNE
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 2. LOAD THE SAVED BRAIN
# ==========================================
print("\nWaking up saved AI Brain...")
model = tf.keras.models.load_model('military_aircraft_brain.keras')

# ==========================================
# 3. GET THE METRICS
# ==========================================
print("\nRunning Evaluation... (This will only take a few seconds)")

# model.evaluate() returns two numbers: the Loss and the Accuracy
loss, accuracy = model.evaluate(validation_dataset)

# Print a clean report!
print("\n" + "="*40)
print("OFFICIAL MODEL METRICS")
print("="*40)
print(f"Validation Accuracy : {accuracy * 100:.2f}%")
print(f"Validation Loss     : {loss:.4f}")
print("="*40)
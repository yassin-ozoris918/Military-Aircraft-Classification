import os
import tensorflow as tf

# Suppress terminal hardware warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Loading saved AI Brain...")
model = tf.keras.models.load_model('military_aircraft_brain.keras')

print("\n")
model.summary()

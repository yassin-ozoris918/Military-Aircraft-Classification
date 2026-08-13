import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

model = tf.keras.models.load_model('military_aircraft_brain.keras')
class_names = ['A10', 'C130', 'F16', 'V22'] 

TARGET_IMAGE_PATH = "C:/college/4th year/second term/Image processing/Our_project/Military_project_data/C130/0a317b1280597e9e84d2891ee88a8bb2_1.jpg"

img = image.load_img(TARGET_IMAGE_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = tf.expand_dims(img_array, 0) 

winning_index = 1 # C130

with tf.GradientTape() as tape:
    x = img_array
    for layer in model.layers:
        print("Calling layer:", layer.name)
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            x = layer(x, training=False)
        except TypeError as e:
            print("Failed with training=False, error:", e)
            x = layer(x)
        if layer.name == 'efficientnetb0':
            conv_outputs = x
            tape.watch(conv_outputs)
            
    predictions = x
    loss = predictions[:, winning_index]

grads = tape.gradient(loss, conv_outputs)
if grads is None:
    print("GRADS ARE NONE!")
else:
    print("Grads shape:", grads.shape)

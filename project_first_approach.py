# importing necessary tools
import tensorflow as tf 
from tensorflow import keras 
from tensorflow.keras.utils import image_dataset_from_directory
import matplotlib.pyplot as plt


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


# Optimization (Caching and Prefetching)
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# the Augmentation Pipeline (The "Tough Love" layer)
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"), # Randomly flip left/right
    keras.layers.RandomRotation(0.1),      # Rotate up to 10%
    keras.layers.RandomZoom(0.1),          # Zoom in/out up to 10%
])


# Building the brain (EFFICIENTNET)

base_model = keras.applications.EfficientNetB0(
    input_shape = (224, 224, 3),
    include_top = False,
    weights='imagenet' 
)

base_model.trainable = False


inputs = keras.Input(shape=(224, 224, 3))  # Tensor
x = data_augmentation(inputs)
x = keras.applications.efficientnet.preprocess_input(x) # Normalization 
x = base_model(x, training=False)


# Building our custom 'Military' brain
x = keras.layers.GlobalAveragePooling2D()(x) 
x = keras.layers.Dropout(0.2)(x)  # Last input for model           
outputs = keras.layers.Dense(len(class_names), activation='softmax')(x)


model = keras.Model(inputs, outputs)

print("\nModel Built Successfully! Here is the architecture:")
model.summary()


# Traninig the AI 

# a) Setting the rules for training 
print("\nPreparing for training...")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate = 0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# b) Start training
EPOCHS = 10

print(f"\nStart training for {EPOCHS} epoches...")
history = model.fit(    # Traninig function
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

# 3. Save the trained model
model.save('military_aircraft_brain.keras')
print("\nTraining Complete and Model Saved.")
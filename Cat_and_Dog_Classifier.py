import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    GlobalAveragePooling2D
)
from tensorflow.keras.applications import ResNet50
import time
import os

# CONFIGURATION

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

TRAIN_DIR = "dataset/Datasets"
TEST_DIR = "dataset/TestClassification"

# DATA GENERATORS

train_datagen = ImageDataGenerator(rescale=1.0 / 255)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# DATASET COUNTS

train_cats = list(train_data.classes).count(0)
train_dogs = list(train_data.classes).count(1)

test_cats = list(test_data.classes).count(0)
test_dogs = list(test_data.classes).count(1)

print("\n===== DATASET SUMMARY =====")
print(f"Training Images - Cats: {train_cats}, Dogs: {train_dogs}")
print(f"Testing Images  - Cats: {test_cats}, Dogs: {test_dogs}")

# MODEL 1: FROM-SCRATCH CNN

scratch_model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

scratch_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining From-Scratch CNN...")
start_time = time.time()

scratch_model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=test_data,
    verbose=1
)

scratch_time = time.time() - start_time
scratch_loss, scratch_accuracy = scratch_model.evaluate(test_data, verbose=0)

# MODEL 2: RESNET50 (TRANSFER LEARNING)

base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # Freeze pretrained layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

resnet_model = Model(inputs=base_model.input, outputs=output)

resnet_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining ResNet50 Transfer Learning Model...")
start_time = time.time()

resnet_model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=test_data,
    verbose=1
)

resnet_time = time.time() - start_time
resnet_loss, resnet_accuracy = resnet_model.evaluate(test_data, verbose=0)

# FINAL RESULTS OUTPUT

print("\n===== FINAL RESULTS =====")

print("\nDATASET USAGE:")
print(f"Training: Cats = {train_cats}, Dogs = {train_dogs}")
print(f"Testing:  Cats = {test_cats}, Dogs = {test_dogs}")

print("\nFROM-SCRATCH CNN RESULTS:")
print(f"Accuracy: {scratch_accuracy * 100:.2f}%")
print(f"Total Training Time: {scratch_time:.2f} seconds")

print("\nRESNET50 TRANSFER LEARNING RESULTS:")
print(f"Accuracy: {resnet_accuracy * 100:.2f}%")
print(f"Total Training Time: {resnet_time:.2f} seconds")

print("\n===== END OF EXPERIMENT =====")

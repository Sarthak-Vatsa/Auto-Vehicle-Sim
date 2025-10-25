# train_lane_detector.py
import os
import json
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from utils import data_generator # Import helpers from utils.py

def build_unet_model(input_shape=(256, 512, 3)):
    """Builds a U-Net model for semantic segmentation."""
    inputs = layers.Input(input_shape)
    # Encoder
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    p1 = layers.MaxPooling2D()(c1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    p2 = layers.MaxPooling2D()(c2)
    # Bottleneck
    b = layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    # Decoder
    u1 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(b)
    u1 = layers.concatenate([u1, c2])
    c3 = layers.Conv2D(32, 3, activation='relu', padding='same')(u1)
    u2 = layers.Conv2DTranspose(16, 2, strides=2, padding='same')(c3)
    u2 = layers.concatenate([u2, c1])
    c4 = layers.Conv2D(16, 3, activation='relu', padding='same')(u2)
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c4)
    return Model(inputs, outputs)

if __name__ == '__main__':
    # --- CONFIGURATION ---
    # !!! ADJUST THESE PATHS TO MATCH YOUR FOLDER STRUCTURE !!!
    DATASET_DIR = './datasets/tusimple/clips'
    JSON_PATH = './datasets/tusimple/label_data_0313.json' 
    IMG_HEIGHT, IMG_WIDTH = 256, 512
    EPOCHS = 20
    BATCH_SIZE = 8
    # --- END CONFIGURATION ---

    annotations = []
    with open(JSON_PATH) as f:
        for line in f:
            annotations.append(json.loads(line))
    
    image_paths = [os.path.join(DATASET_DIR, ann['raw_file']) for ann in annotations]
    
    train_paths, val_paths, train_anns, val_anns = train_test_split(image_paths, annotations, test_size=0.2, random_state=42)

    model = build_unet_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    train_gen = data_generator(train_paths, train_anns, BATCH_SIZE, (IMG_WIDTH, IMG_HEIGHT))
    val_gen = data_generator(val_paths, val_anns, BATCH_SIZE, (IMG_WIDTH, IMG_HEIGHT))

    print("--- Starting Lane Detector Training ---")
    model.fit(
        train_gen,
        steps_per_epoch=len(train_paths) // BATCH_SIZE,
        validation_data=val_gen,
        validation_steps=len(val_paths) // BATCH_SIZE,
        epochs=EPOCHS
    )

    model.save('./trained_models/lane_detector.h5')
    print("\n--- Training complete! Model saved to 'trained_models/lane_detector.h5' ---")
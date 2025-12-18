"""
Train Emotion Classification Model
Trains MobileNetV2 on FER2013 dataset OR Visual image dataset
Supports both CSV (FER2013) and image folder structure
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import cv2

# Data paths - will try multiple sources 
FER2013_PATH = "data/raw/fer2013/fer2013.csv"
VISUAL_TRAIN_PATH = "data/Visual/train"
VISUAL_TEST_PATH = "data/Visual/test"

# Balanced data paths (preferred if available)
BALANCED_TRAIN_PATH = "data/processed/balanced_train"
BALANCED_TEST_PATH = "data/processed/balanced_test"

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True, parents=True)
IMG_SIZE = 48
NUM_CLASSES = 7

# Emotion mapping for Visual dataset
EMOTION_TO_INDEX = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'neutral': 4,
    'sad': 5,
    'surprise': 6
}

def load_fer2013():
    """Load FER2013 dataset from CSV."""
    print("📦 Loading FER2013 dataset from CSV...")
    df = pd.read_csv(FER2013_PATH)
    pixels = df['pixels'].tolist()
    X = np.array([np.fromstring(p, sep=' ') for p in pixels])
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype('float32') / 255.0
    y = df['emotion'].values
    return train_test_split(X, y, test_size=0.2, random_state=42)

def load_visual_images(train_path=None, test_path=None):
    """Load Visual dataset from image folders."""
    if train_path is None:
        train_path = Path(VISUAL_TRAIN_PATH)
    else:
        train_path = Path(train_path)
    
    if test_path is None:
        test_path = Path(VISUAL_TEST_PATH)
    else:
        test_path = Path(test_path)
    
    print(f"📦 Loading Visual dataset from image folders...")
    print(f"   Train: {train_path}")
    print(f"   Test:  {test_path}")
    
    if not train_path.exists():
        raise FileNotFoundError(f"Visual train directory not found: {train_path}")
    
    X_train, y_train = [], []
    X_test, y_test = [], []
    
    # Load training data
    print("  Loading training images...")
    for emotion_folder in train_path.iterdir():
        if emotion_folder.is_dir() and emotion_folder.name in EMOTION_TO_INDEX:
            emotion_label = EMOTION_TO_INDEX[emotion_folder.name]
            
            image_files = list(emotion_folder.glob("*.jpg")) + list(emotion_folder.glob("*.png"))
            print(f"    {emotion_folder.name}: {len(image_files)} images")
            
            for img_path in image_files:
                try:
                    # Load and preprocess image
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = img.astype('float32') / 255.0
                    
                    X_train.append(img)
                    y_train.append(emotion_label)
                except Exception as e:
                    print(f"    ⚠️  Error loading {img_path.name}: {e}")
    
    # Load test data if available
    if test_path.exists():
        print("  Loading test images...")
        for emotion_folder in test_path.iterdir():
            if emotion_folder.is_dir() and emotion_folder.name in EMOTION_TO_INDEX:
                emotion_label = EMOTION_TO_INDEX[emotion_folder.name]
                
                image_files = list(emotion_folder.glob("*.jpg")) + list(emotion_folder.glob("*.png"))
                print(f"    {emotion_folder.name}: {len(image_files)} images")
                
                for img_path in image_files:
                    try:
                        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            continue
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        img = img.astype('float32') / 255.0
                        
                        X_test.append(img)
                        y_test.append(emotion_label)
                    except Exception as e:
                        print(f"    ⚠️  Error loading {img_path.name}: {e}")
    
    # Convert to numpy arrays
    X_train = np.array(X_train).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y_train = np.array(y_train)
    
    if len(X_test) > 0:
        X_test = np.array(X_test).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        y_test = np.array(y_test)
    else:
        # Split train into train/test if no test set available
        print("  No test set found, splitting training data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
    
    print(f"\n  ✓ Loaded {len(X_train)} training images")
    print(f"  ✓ Loaded {len(X_test)} test images")
    
    return X_train, X_test, y_train, y_test

def load_data():
    """Load training data from available sources (prefers balanced data)."""
    # Try balanced data first (best option - already preprocessed)
    if Path(BALANCED_TRAIN_PATH).exists() and Path(BALANCED_TEST_PATH).exists():
        print("✓ Using BALANCED & PREPROCESSED dataset")
        return load_visual_images(
            train_path=BALANCED_TRAIN_PATH,
            test_path=BALANCED_TEST_PATH
        )
    
    # Try FER2013 CSV
    if Path(FER2013_PATH).exists():
        print("⚠️  Using FER2013 dataset (may be imbalanced)")
        print("   Tip: Run scripts/preprocess_and_balance_data.py for better results")
        return load_fer2013()
    
    # Try Visual dataset (unbalanced)
    elif Path(VISUAL_TRAIN_PATH).exists():
        print("⚠️  Using UNBALANCED Visual dataset")
        print("   SEVERE class imbalance detected (16.55:1 ratio)")
        print("   Tip: Run scripts/preprocess_and_balance_data.py to fix this!")
        return load_visual_images()
    
    else:
        raise FileNotFoundError(
            f"No dataset found. Please:\n"
            f"  1. Run: python scripts/preprocess_and_balance_data.py\n"
            f"  OR ensure data exists at:\n"
            f"     - {FER2013_PATH}\n"
            f"     - {VISUAL_TRAIN_PATH}"
        )

def build_model():
    """Build emotion classification model with unfrozen layers for better learning."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Unfreeze the last 30 layers for fine-tuning
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    
    print(f"  Base model: {len(base.layers)} total layers")
    print(f"  Trainable layers: {sum([1 for layer in base.layers if layer.trainable])}")

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = layers.Conv2D(3, (1, 1))(inputs)  # grayscale → RGB
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)  # Increased from 128
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    
    # Use lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(5e-4),  # Reduced from 1e-3
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_model():
    """Train emotion model with AGGRESSIVE class weights to handle severe imbalance."""
    X_train, X_test, y_train, y_test = load_data()
    
    # Check if data is balanced
    unique, counts = np.unique(y_train, return_counts=True)
    class_distribution = dict(zip(unique, counts))
    max_count = max(counts)
    min_count = min(counts)
    imbalance_ratio = max_count / min_count if min_count > 0 else 1.0
    
    is_balanced = imbalance_ratio < 1.5  # Consider balanced if ratio < 1.5:1
    
    print(f"\n{'='*70}")
    print(f"DATA ANALYSIS")
    print(f"{'='*70}")
    print(f"  Class distribution: {class_distribution}")
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
    print(f"  Status: {'✅ BALANCED' if is_balanced else '⚠️ IMBALANCED'}")
    
    if is_balanced:
        print(f"\n✅ Using balanced data - class weights NOT needed")
        print(f"   Light augmentation will be applied")
        use_class_weights = False
        augmentation_level = "light"
    else:
        print(f"\n⚠️ Using imbalanced data - applying AGGRESSIVE fixes")
        print(f"   Class weights: 2x balanced")
        print(f"   Augmentation: HEAVY")
        use_class_weights = True
        augmentation_level = "heavy"
    
    # Calculate class weights only if needed
    class_weights = None
    if use_class_weights:
        print("\n⚖️  Calculating class weights for SEVERELY imbalanced data...")
        print("   Dataset has 25% happy, 17% neutral, but only 1.5% disgust")
        
        class_weights_array = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        
        # MULTIPLY weights by 2 for extra emphasis on minority classes
        class_weights_array = class_weights_array * 2.0
        class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
        
        print("\nAggressive class weights (2x balanced):")
        emotion_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        for i, (name, weight) in enumerate(zip(emotion_names, class_weights_array)):
            count = np.sum(y_train == i)
            print(f"  {name:10s}: weight={weight:6.2f}  (n={count:5d})")
    
    model = build_model()

    print(f"\n{'='*70}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*70}")
    
    # Configure augmentation based on data balance
    if augmentation_level == "light":
        # Light augmentation for balanced data
        print(f"  Strategy: Light augmentation (data is already balanced)")
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
    else:
        # AGGRESSIVE augmentation for imbalanced data
        print(f"  Strategy: HEAVY augmentation (compensate for class imbalance)")
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=25,
            width_shift_range=0.15,
            height_shift_range=0.15,
            zoom_range=0.15,
            horizontal_flip=True,
            shear_range=0.1,
            fill_mode='nearest'
        )
    
    datagen.fit(X_train)
    
    # Training with AGGRESSIVE class weights
    print(f"\n  Steps per epoch: {len(X_train) // 32}")
    print(f"  Validation samples: {len(X_test)}")
    
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        steps_per_epoch=len(X_train) // 32,
        validation_data=(X_test, y_test),
        epochs=20,  # Increased from 10
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=8,  # Increased from 5
                restore_best_weights=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',  # Changed to val_accuracy
                factor=0.5,
                patience=4,  # Increased from 3
                min_lr=1e-7,
                verbose=1
            )
        ],
        verbose=1
    )

    # Evaluate
    print("\n📊 Evaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    print("\n💾 Saving model...")
    try:
        # Try to save in native Keras format
        model.save(MODEL_DIR / "emotion_model.keras")
        print(f"  ✓ Saved: {MODEL_DIR / 'emotion_model.keras'}")
    except Exception as e:
        print(f"  ⚠️ Could not save .keras format: {e}")
        print("  Trying HDF5 format...")
        try:
            model.save(MODEL_DIR / "emotion_model.h5")
            print(f"  ✓ Saved: {MODEL_DIR / 'emotion_model.h5'}")
        except Exception as e2:
            print(f"  ⚠️ Could not save .h5 format: {e2}")
            print("  Will only save TFLite model")

    # Convert to quantized TFLite
    print("🔧 Converting to TensorFlow Lite (INT8)...")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(MODEL_DIR / "emotion_model.tflite", "wb") as f:
            f.write(tflite_model)
        print(f"✅ Saved: {MODEL_DIR / 'emotion_model.tflite'}")
    except Exception as e:
        print(f"❌ Error converting to TFLite: {e}")
        print("Please check disk space and file permissions")
    
    return history

if __name__ == "__main__":
    train_model()

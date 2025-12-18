"""
Data Preprocessing and Balancing for Emotion Recognition
Handles severe class imbalance through intelligent sampling and augmentation
"""
import numpy as np
import cv2
from pathlib import Path
from collections import Counter
import random
from tqdm import tqdm
import shutil
from sklearn.utils import resample

# Configuration
SOURCE_TRAIN = Path("data/Visual/train")
SOURCE_TEST = Path("data/Visual/test")
OUTPUT_TRAIN = Path("data/processed/balanced_train")
OUTPUT_TEST = Path("data/processed/balanced_test")

IMG_SIZE = 48
TARGET_SAMPLES_PER_CLASS = 5000  # Balance to this number

EMOTION_MAP = {
    'angry': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'neutral': 4,
    'sad': 5,
    'surprise': 6
}

def apply_augmentation(img, aug_type):
    """Apply specific augmentation to image."""
    if aug_type == 'flip':
        return cv2.flip(img, 1)
    
    elif aug_type == 'brightness':
        factor = random.uniform(0.7, 1.3)
        return np.clip(img * factor, 0, 255).astype(np.uint8)
    
    elif aug_type == 'contrast':
        factor = random.uniform(0.8, 1.2)
        mean = img.mean()
        return np.clip((img - mean) * factor + mean, 0, 255).astype(np.uint8)
    
    elif aug_type == 'rotate':
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
        return cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE))
    
    elif aug_type == 'shift':
        dx = random.randint(-5, 5)
        dy = random.randint(-5, 5)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE))
    
    elif aug_type == 'zoom':
        zoom = random.uniform(0.9, 1.1)
        h, w = img.shape
        new_h, new_w = int(h * zoom), int(w * zoom)
        resized = cv2.resize(img, (new_w, new_h))
        
        if zoom > 1:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return resized[start_h:start_h+h, start_w:start_w+w]
        else:
            # Pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            return cv2.copyMakeBorder(resized, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_REPLICATE)
    
    elif aug_type == 'noise':
        noise = np.random.normal(0, 10, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    
    return img

def preprocess_image(img_path):
    """Load and preprocess single image."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    
    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Histogram equalization for better contrast
    img = cv2.equalizeHist(img)
    
    return img

def analyze_class_distribution(data_dir):
    """Analyze current class distribution."""
    print(f"\n📊 Analyzing: {data_dir.name}")
    print("-" * 60)
    
    distribution = {}
    for emotion_folder in sorted(data_dir.iterdir()):
        if emotion_folder.is_dir() and emotion_folder.name in EMOTION_MAP:
            count = len(list(emotion_folder.glob('*.jpg'))) + len(list(emotion_folder.glob('*.png')))
            distribution[emotion_folder.name] = count
    
    total = sum(distribution.values())
    
    for emotion, count in sorted(distribution.items()):
        percentage = (count / total * 100) if total > 0 else 0
        bar = '█' * int(percentage / 2)
        print(f"  {emotion:10s}: {count:5d} ({percentage:5.2f}%) {bar}")
    
    print(f"  {'TOTAL':10s}: {total:5d}")
    
    max_count = max(distribution.values())
    min_count = min(distribution.values())
    imbalance = max_count / min_count if min_count > 0 else float('inf')
    print(f"\n  Imbalance ratio: {imbalance:.2f}:1")
    
    return distribution

def balance_dataset(source_dir, output_dir, target_samples):
    """Balance dataset through intelligent oversampling and undersampling."""
    print(f"\n🔄 Balancing dataset: {source_dir.name} → {output_dir.name}")
    print(f"   Target: {target_samples} samples per class")
    print("-" * 60)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for emotion in EMOTION_MAP.keys():
        emotion_output = output_dir / emotion
        emotion_output.mkdir(exist_ok=True)
    
    # Process each emotion class
    for emotion in tqdm(EMOTION_MAP.keys(), desc="Processing emotions"):
        emotion_folder = source_dir / emotion
        emotion_output = output_dir / emotion
        
        if not emotion_folder.exists():
            print(f"  ⚠️  {emotion}: folder not found, skipping")
            continue
        
        # Load all images
        image_files = list(emotion_folder.glob('*.jpg')) + list(emotion_folder.glob('*.png'))
        current_count = len(image_files)
        
        if current_count == 0:
            print(f"  ⚠️  {emotion}: no images found")
            continue
        
        # Load and preprocess all images
        images = []
        for img_path in image_files:
            img = preprocess_image(img_path)
            if img is not None:
                images.append(img)
        
        if len(images) == 0:
            continue
        
        # Strategy depends on current count vs target
        if current_count >= target_samples:
            # UNDERSAMPLE: Random selection
            selected_images = random.sample(images, target_samples)
            strategy = f"Undersampled {current_count} → {target_samples}"
        
        else:
            # OVERSAMPLE: Keep all + augment to reach target
            selected_images = images.copy()
            needed = target_samples - len(selected_images)
            
            # Augmentation types
            aug_types = ['flip', 'brightness', 'contrast', 'rotate', 'shift', 'zoom', 'noise']
            
            # Generate augmented images
            for i in range(needed):
                # Random source image
                source_img = random.choice(images)
                
                # Apply random augmentation
                aug_type = random.choice(aug_types)
                augmented = apply_augmentation(source_img, aug_type)
                selected_images.append(augmented)
            
            strategy = f"Oversampled {current_count} → {target_samples} (+{needed} augmented)"
        
        # Save balanced images
        for idx, img in enumerate(selected_images):
            output_path = emotion_output / f"{emotion}_{idx:05d}.jpg"
            cv2.imwrite(str(output_path), img)
        
        print(f"  ✓ {emotion:10s}: {strategy}")
    
    print("\n✓ Balancing complete!")

def validate_balanced_data(data_dir):
    """Validate that data is properly balanced."""
    print(f"\n✅ Validating balanced dataset: {data_dir.name}")
    print("-" * 60)
    
    distribution = {}
    for emotion_folder in sorted(data_dir.iterdir()):
        if emotion_folder.is_dir() and emotion_folder.name in EMOTION_MAP:
            count = len(list(emotion_folder.glob('*.jpg')))
            distribution[emotion_folder.name] = count
    
    # Check variance
    counts = list(distribution.values())
    mean_count = np.mean(counts)
    std_count = np.std(counts)
    cv = (std_count / mean_count * 100) if mean_count > 0 else 0
    
    for emotion, count in sorted(distribution.items()):
        diff = count - mean_count
        status = "✓" if abs(diff) < mean_count * 0.05 else "⚠️"
        print(f"  {status} {emotion:10s}: {count:5d} (diff: {diff:+6.0f})")
    
    print(f"\n  Mean: {mean_count:.0f}, Std: {std_count:.2f}, CV: {cv:.2f}%")
    
    if cv < 5:
        print("  ✅ EXCELLENT: Data is well balanced!")
    elif cv < 10:
        print("  ✓ GOOD: Data is reasonably balanced")
    else:
        print("  ⚠️  WARNING: Data still has some imbalance")
    
    return distribution

def prune_corrupted_images(data_dir):
    """Remove corrupted or invalid images."""
    print(f"\n🔍 Pruning corrupted images from: {data_dir.name}")
    print("-" * 60)
    
    corrupted_count = 0
    total_checked = 0
    
    for emotion_folder in data_dir.iterdir():
        if emotion_folder.is_dir() and emotion_folder.name in EMOTION_MAP:
            image_files = list(emotion_folder.glob('*.jpg')) + list(emotion_folder.glob('*.png'))
            
            for img_path in image_files:
                total_checked += 1
                try:
                    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if img is None or img.size == 0:
                        print(f"  ✗ Removing corrupted: {img_path.name}")
                        img_path.unlink()
                        corrupted_count += 1
                except Exception as e:
                    print(f"  ✗ Removing invalid: {img_path.name} ({e})")
                    img_path.unlink()
                    corrupted_count += 1
    
    print(f"\n  Checked: {total_checked} images")
    print(f"  Removed: {corrupted_count} corrupted images")
    print(f"  ✓ Clean: {total_checked - corrupted_count} images")

def main():
    """Main preprocessing pipeline."""
    print("=" * 70)
    print("DATA PREPROCESSING & BALANCING PIPELINE")
    print("=" * 70)
    
    # Step 1: Analyze original distribution
    print("\n" + "=" * 70)
    print("STEP 1: ANALYZE ORIGINAL DATA")
    print("=" * 70)
    
    train_dist = analyze_class_distribution(SOURCE_TRAIN)
    test_dist = analyze_class_distribution(SOURCE_TEST)
    
    # Step 2: Prune corrupted images
    print("\n" + "=" * 70)
    print("STEP 2: PRUNE CORRUPTED IMAGES")
    print("=" * 70)
    
    prune_corrupted_images(SOURCE_TRAIN)
    prune_corrupted_images(SOURCE_TEST)
    
    # Step 3: Balance training data
    print("\n" + "=" * 70)
    print("STEP 3: BALANCE TRAINING DATA")
    print("=" * 70)
    
    balance_dataset(SOURCE_TRAIN, OUTPUT_TRAIN, TARGET_SAMPLES_PER_CLASS)
    
    # Step 4: Balance test data (smaller target)
    print("\n" + "=" * 70)
    print("STEP 4: BALANCE TEST DATA")
    print("=" * 70)
    
    test_target = TARGET_SAMPLES_PER_CLASS // 5  # 20% of training size
    balance_dataset(SOURCE_TEST, OUTPUT_TEST, test_target)
    
    # Step 5: Validate balanced data
    print("\n" + "=" * 70)
    print("STEP 5: VALIDATE BALANCED DATA")
    print("=" * 70)
    
    validate_balanced_data(OUTPUT_TRAIN)
    validate_balanced_data(OUTPUT_TEST)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print(f"\n✅ Preprocessing complete!")
    print(f"\n   Original training: {sum(train_dist.values())} images (imbalanced)")
    print(f"   Balanced training: {OUTPUT_TRAIN} ({TARGET_SAMPLES_PER_CLASS * 7} images)")
    print(f"\n   Original test: {sum(test_dist.values())} images (imbalanced)")
    print(f"   Balanced test: {OUTPUT_TEST} ({test_target * 7} images)")
    
    print(f"\n📝 Next steps:")
    print(f"   1. Update train_emotion_model.py to use: {OUTPUT_TRAIN}")
    print(f"   2. Train with balanced data for unbiased model")
    print(f"   3. Expect better prediction across ALL emotions")

if __name__ == "__main__":
    main()

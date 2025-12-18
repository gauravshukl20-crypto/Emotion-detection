from pathlib import Path
import numpy as np

train_dir = Path('data/Visual/train')
test_dir = Path('data/Visual/test')

print("=" * 60)
print("TRAINING DATA DISTRIBUTION")
print("=" * 60)

emotion_counts_train = {}
for emotion_folder in train_dir.iterdir():
    if emotion_folder.is_dir():
        count = len(list(emotion_folder.glob('*.jpg'))) + len(list(emotion_folder.glob('*.png')))
        emotion_counts_train[emotion_folder.name] = count

total_train = sum(emotion_counts_train.values())
print(f"\nTraining images:")
for emotion, count in sorted(emotion_counts_train.items()):
    percentage = count / total_train * 100
    print(f"  {emotion:10s}: {count:6d} ({percentage:5.2f}%)")
print(f"  {'TOTAL':10s}: {total_train:6d}")

print("\n" + "=" * 60)
print("TEST DATA DISTRIBUTION")
print("=" * 60)

emotion_counts_test = {}
for emotion_folder in test_dir.iterdir():
    if emotion_folder.is_dir():
        count = len(list(emotion_folder.glob('*.jpg'))) + len(list(emotion_folder.glob('*.png')))
        emotion_counts_test[emotion_folder.name] = count

total_test = sum(emotion_counts_test.values())
print(f"\nTest images:")
for emotion, count in sorted(emotion_counts_test.items()):
    percentage = count / total_test * 100
    print(f"  {emotion:10s}: {count:6d} ({percentage:5.2f}%)")
print(f"  {'TOTAL':10s}: {total_test:6d}")

# Check for severe imbalance
print("\n" + "=" * 60)
print("CLASS IMBALANCE ANALYSIS")
print("=" * 60)

max_count = max(emotion_counts_train.values())
min_count = min(emotion_counts_train.values())
imbalance_ratio = max_count / min_count

print(f"\nImbalance ratio: {imbalance_ratio:.2f}:1")
print(f"Most common: {max(emotion_counts_train, key=emotion_counts_train.get)} ({max_count})")
print(f"Least common: {min(emotion_counts_train, key=emotion_counts_train.get)} ({min_count})")

if imbalance_ratio > 5:
    print("\n⚠️  SEVERE CLASS IMBALANCE DETECTED!")
    print("   This can cause model to be biased towards majority classes")
elif imbalance_ratio > 3:
    print("\n⚠️  MODERATE CLASS IMBALANCE")
else:
    print("\n✓ Class distribution is reasonably balanced")

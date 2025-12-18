"""
Data Preparation Script
Helps organize and prepare data for training and testing
"""
import os
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def create_directory_structure():
    """Create complete data directory structure."""
    print("Creating directory structure...")
    
    directories = [
        DATA_DIR / "raw" / "fer2013",
        DATA_DIR / "raw" / "videos" / "train",
        DATA_DIR / "raw" / "videos" / "val",
        DATA_DIR / "raw" / "videos" / "test",
        DATA_DIR / "raw" / "audio" / "train" / "high_confidence",
        DATA_DIR / "raw" / "audio" / "train" / "medium_confidence",
        DATA_DIR / "raw" / "audio" / "train" / "low_confidence",
        DATA_DIR / "raw" / "audio" / "val" / "high_confidence",
        DATA_DIR / "raw" / "audio" / "val" / "medium_confidence",
        DATA_DIR / "raw" / "audio" / "val" / "low_confidence",
        DATA_DIR / "raw" / "audio" / "test" / "high_confidence",
        DATA_DIR / "raw" / "audio" / "test" / "medium_confidence",
        DATA_DIR / "raw" / "audio" / "test" / "low_confidence",
        DATA_DIR / "processed" / "video_frames",
        DATA_DIR / "processed" / "face_crops",
        DATA_DIR / "processed" / "audio_features",
        DATA_DIR / "video_samples",
        DATA_DIR / "audio_samples"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory.relative_to(PROJECT_ROOT)}")
    
    print("✅ Directory structure created!\n")


def create_template_labels_file():
    """Create template labels.csv file with proper structure."""
    print("Creating template labels.csv...")
    
    labels_file = DATA_DIR / "labels.csv"
    
    # Sample data
    data = {
        'filename': [
            'sample_video_1.mp4',
            'sample_video_2.mp4',
            'sample_audio_1.wav',
            'sample_audio_2.wav'
        ],
        'file_type': ['video', 'video', 'audio', 'audio'],
        'emotion': ['happy', 'sad', 'neutral', 'neutral'],
        'confidence_score': [0.85, 0.72, 0.88, 0.62],
        'confidence_label': ['high', 'medium', 'high', 'medium'],
        'duration_sec': [5.2, 4.8, 3.5, 4.2],
        'quality': ['good', 'medium', 'good', 'medium'],
        'split': ['test', 'test', 'test', 'test'],
        'notes': [
            'Clear facial expressions',
            'Low lighting conditions',
            'Clear speech with confidence',
            'Some background noise'
        ]
    }
    
    df = pd.DataFrame(data)
    df.to_csv(labels_file, index=False)
    
    print(f"  ✓ Created: {labels_file}")
    print(f"  ✓ Template with {len(df)} sample entries")
    print(f"\nColumn descriptions:")
    print(f"  - filename: File name (should match actual files)")
    print(f"  - file_type: video | audio | combined")
    print(f"  - emotion: angry | disgusted | fearful | happy | neutral | sad | surprised")
    print(f"  - confidence_score: Float 0.0-1.0 (ground truth)")
    print(f"  - confidence_label: low | medium | high")
    print(f"  - duration_sec: Duration in seconds")
    print(f"  - quality: poor | medium | good")
    print(f"  - split: train | val | test")
    print(f"  - notes: Any additional information\n")


def split_audio_data():
    """Split audio data into train/val/test sets."""
    print("Checking audio data for splitting...")
    
    audio_dir = DATA_DIR / "raw" / "audio"
    train_dir = audio_dir / "train"
    val_dir = audio_dir / "val"
    test_dir = audio_dir / "test"
    
    # Check if there's data to split
    audio_files = list(train_dir.rglob("*.wav")) + list(train_dir.rglob("*.mp3"))
    
    if len(audio_files) == 0:
        print("  ⚠️  No audio files found to split")
        print(f"  Add audio files to: {train_dir}")
        return
    
    print(f"  Found {len(audio_files)} audio files")
    
    # Split: 70% train, 15% val, 15% test
    train_files, temp_files = train_test_split(audio_files, test_size=0.3, random_state=42)
    val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)
    
    print(f"  Split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    
    # Copy files to respective directories
    for file_path in val_files:
        # Determine confidence level from parent directory
        conf_level = file_path.parent.name
        dest_dir = val_dir / conf_level
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        dest_path = dest_dir / file_path.name
        if not dest_path.exists():
            shutil.copy2(file_path, dest_path)
    
    for file_path in test_files:
        conf_level = file_path.parent.name
        dest_dir = test_dir / conf_level
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        dest_path = dest_dir / file_path.name
        if not dest_path.exists():
            shutil.copy2(file_path, dest_path)
    
    print(f"  ✓ Data split complete!")


def generate_data_statistics():
    """Generate statistics about the current data."""
    print("Generating data statistics...")
    
    stats = {
        "fer2013": {},
        "audio": {},
        "test_samples": {},
        "labels": {}
    }
    
    # FER2013 stats
    fer_path = DATA_DIR / "raw" / "fer2013" / "fer2013.csv"
    if fer_path.exists():
        try:
            df = pd.read_csv(fer_path)
            stats["fer2013"]["total_samples"] = len(df)
            
            if 'Usage' in df.columns:
                stats["fer2013"]["train"] = len(df[df['Usage'] == 'Training'])
                stats["fer2013"]["val"] = len(df[df['Usage'] == 'PublicTest'])
                stats["fer2013"]["test"] = len(df[df['Usage'] == 'PrivateTest'])
            
            if 'emotion' in df.columns:
                emotions = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
                emotion_dist = df['emotion'].value_counts().to_dict()
                stats["fer2013"]["emotion_distribution"] = {
                    emotions[idx]: emotion_dist.get(idx, 0) for idx in range(7)
                }
        except Exception as e:
            stats["fer2013"]["error"] = str(e)
    else:
        stats["fer2013"]["status"] = "Not found"
    
    # Audio stats
    audio_dir = DATA_DIR / "raw" / "audio"
    for split in ['train', 'val', 'test']:
        split_dir = audio_dir / split
        if split_dir.exists():
            audio_files = list(split_dir.rglob("*.wav")) + list(split_dir.rglob("*.mp3"))
            stats["audio"][split] = len(audio_files)
            
            # Count by confidence level
            for conf in ['high_confidence', 'medium_confidence', 'low_confidence']:
                conf_files = list((split_dir / conf).glob("*.wav")) + \
                            list((split_dir / conf).glob("*.mp3"))
                stats["audio"][f"{split}_{conf}"] = len(conf_files)
    
    # Test samples
    video_samples = list((DATA_DIR / "video_samples").glob("*.mp4")) + \
                   list((DATA_DIR / "video_samples").glob("*.avi"))
    audio_samples = list((DATA_DIR / "audio_samples").glob("*.wav")) + \
                   list((DATA_DIR / "audio_samples").glob("*.mp3"))
    
    stats["test_samples"]["video_files"] = len(video_samples)
    stats["test_samples"]["audio_files"] = len(audio_samples)
    
    # Labels stats
    labels_file = DATA_DIR / "labels.csv"
    if labels_file.exists():
        try:
            df = pd.read_csv(labels_file)
            stats["labels"]["total_entries"] = len(df)
            
            if 'file_type' in df.columns:
                stats["labels"]["by_type"] = df['file_type'].value_counts().to_dict()
            
            if 'emotion' in df.columns:
                stats["labels"]["emotions"] = df['emotion'].value_counts().to_dict()
            
            if 'confidence_score' in df.columns:
                stats["labels"]["confidence_mean"] = float(df['confidence_score'].mean())
                stats["labels"]["confidence_std"] = float(df['confidence_score'].std())
        except Exception as e:
            stats["labels"]["error"] = str(e)
    else:
        stats["labels"]["status"] = "Not found"
    
    # Save statistics
    stats_file = DATA_DIR / "data_statistics.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"  ✓ Statistics saved to: {stats_file}")
    
    # Print summary
    print("\n📊 Data Statistics Summary:")
    print(f"\n  FER2013 (Emotion Training):")
    if 'total_samples' in stats['fer2013']:
        print(f"    Total: {stats['fer2013']['total_samples']}")
        if 'train' in stats['fer2013']:
            print(f"    Train: {stats['fer2013']['train']}")
            print(f"    Val:   {stats['fer2013']['val']}")
            print(f"    Test:  {stats['fer2013']['test']}")
    else:
        print(f"    Status: {stats['fer2013'].get('status', 'Error')}")
    
    print(f"\n  Audio Data:")
    print(f"    Train: {stats['audio'].get('train', 0)}")
    print(f"    Val:   {stats['audio'].get('val', 0)}")
    print(f"    Test:  {stats['audio'].get('test', 0)}")
    
    print(f"\n  Test Samples:")
    print(f"    Videos: {stats['test_samples']['video_files']}")
    print(f"    Audio:  {stats['test_samples']['audio_files']}")
    
    print(f"\n  Labels File:")
    if 'total_entries' in stats['labels']:
        print(f"    Entries: {stats['labels']['total_entries']}")
    else:
        print(f"    Status: {stats['labels'].get('status', 'Error')}")
    
    print()


def create_readme():
    """Create/update README in data directory."""
    print("Creating data README...")
    
    readme_content = """# Data Directory

This directory contains all datasets for training and testing the Emotion-Confidence-Analyzer.

## Directory Structure

```
data/
├── raw/                          # Original, unprocessed data
│   ├── fer2013/                 # FER2013 emotion dataset
│   ├── videos/                  # Raw video files (train/val/test)
│   └── audio/                   # Raw audio files (train/val/test)
├── processed/                    # Preprocessed data (generated)
├── video_samples/                # Test video samples
├── audio_samples/                # Test audio samples
├── labels.csv                    # Ground truth labels
└── data_statistics.json          # Dataset statistics
```

## Datasets

### FER2013 (Facial Expression Recognition)
- **Location**: `raw/fer2013/fer2013.csv`
- **Purpose**: Training video emotion model
- **Size**: ~35,000 images
- **Download**: https://www.kaggle.com/datasets/msambare/fer2013

### Audio Confidence Data
- **Location**: `raw/audio/`
- **Purpose**: Training audio confidence model
- **Structure**: Organized by confidence level (high/medium/low)
- **Format**: WAV or MP3 files

## Adding New Data

1. **For Training**:
   - Video emotion: Add to `raw/videos/train/`
   - Audio confidence: Add to `raw/audio/train/`

2. **For Testing**:
   - Videos: Add to `video_samples/`
   - Audio: Add to `audio_samples/`
   - Update `labels.csv` with ground truth

3. **Labels Format** (`labels.csv`):
   ```csv
   filename,file_type,emotion,confidence_score,split,notes
   video1.mp4,video,happy,0.85,test,Clear expressions
   audio1.wav,audio,neutral,0.72,test,Clear speech
   ```

## Data Validation

Run the validation script to check data integrity:
```bash
python scripts/validate_data.py
```

## Data Statistics

View current data statistics:
```bash
python scripts/prepare_data.py
```

Statistics are saved in `data_statistics.json`.

## Notes

- Keep raw data immutable
- Processed data is regenerated as needed
- Always backup important datasets
- Track data versions for reproducibility

---
Last updated: Auto-generated by prepare_data.py
"""
    
    readme_path = DATA_DIR / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"  ✓ Created: {readme_path}\n")


def main():
    """Main preparation function."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "DATA PREPARATION SCRIPT" + " " * 29 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    create_directory_structure()
    
    # Check if labels.csv exists, create template if not
    if not (DATA_DIR / "labels.csv").exists():
        create_template_labels_file()
    else:
        print("labels.csv already exists, skipping template creation\n")
    
    split_audio_data()
    generate_data_statistics()
    create_readme()
    
    print("=" * 70)
    print("✅ Data preparation complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Download FER2013 dataset if not present")
    print("  2. Add your audio training data")
    print("  3. Add test samples")
    print("  4. Update labels.csv")
    print("  5. Run: python scripts/validate_data.py")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()

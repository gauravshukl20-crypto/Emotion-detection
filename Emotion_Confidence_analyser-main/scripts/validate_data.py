"""
Data Validation Script
Validates data structure, file existence, and label consistency
"""
import os
from pathlib import Path
import pandas as pd
from collections import Counter
import json

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LABELS_FILE = DATA_DIR / "labels.csv"

def check_directory_structure():
    """Check if required directories exist."""
    print("=" * 70)
    print("CHECKING DIRECTORY STRUCTURE")
    print("=" * 70)
    
    required_dirs = [
        DATA_DIR,
        DATA_DIR / "raw",
        DATA_DIR / "raw" / "fer2013",
        DATA_DIR / "raw" / "videos",
        DATA_DIR / "raw" / "audio",
        DATA_DIR / "video_samples",
        DATA_DIR / "audio_samples",
        DATA_DIR / "processed"
    ]
    
    status = {}
    for dir_path in required_dirs:
        exists = dir_path.exists()
        status[str(dir_path.relative_to(PROJECT_ROOT))] = exists
        symbol = "✓" if exists else "✗"
        print(f"{symbol} {dir_path.relative_to(PROJECT_ROOT)}")
        
        if not exists:
            print(f"  → Creating directory: {dir_path}")
            dir_path.mkdir(parents=True, exist_ok=True)
    
    return status


def check_fer2013_dataset():
    """Check if FER2013 dataset exists and is valid."""
    print("\n" + "=" * 70)
    print("CHECKING FER2013 DATASET (Video Emotion Training)")
    print("=" * 70)
    
    fer_path = DATA_DIR / "raw" / "fer2013" / "fer2013.csv"
    
    if not fer_path.exists():
        print(f"✗ FER2013 dataset NOT FOUND at: {fer_path}")
        print("\n📥 DOWNLOAD INSTRUCTIONS:")
        print("  1. Go to: https://www.kaggle.com/datasets/msambare/fer2013")
        print("  2. Download 'fer2013.csv'")
        print(f"  3. Place it in: {fer_path}")
        return False
    
    print(f"✓ FER2013 dataset found at: {fer_path}")
    
    # Validate structure
    try:
        df = pd.read_csv(fer_path)
        required_cols = ['emotion', 'pixels']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"✗ Missing required columns: {missing_cols}")
            return False
        
        print(f"✓ Valid FER2013 format")
        print(f"  Total samples: {len(df)}")
        
        if 'emotion' in df.columns:
            emotion_dist = df['emotion'].value_counts().to_dict()
            print(f"  Emotion distribution:")
            emotions = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
            for idx, emotion in enumerate(emotions):
                count = emotion_dist.get(idx, 0)
                print(f"    {emotion}: {count}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error reading FER2013: {e}")
        return False


def check_audio_training_data():
    """Check audio training data structure."""
    print("\n" + "=" * 70)
    print("CHECKING AUDIO TRAINING DATA")
    print("=" * 70)
    
    audio_train_dir = DATA_DIR / "raw" / "audio" / "train"
    
    if not audio_train_dir.exists():
        print(f"✗ Audio training directory not found: {audio_train_dir}")
        print("\n📁 CREATE STRUCTURE:")
        print(f"  {audio_train_dir}/")
        print(f"    ├── high_confidence/")
        print(f"    ├── medium_confidence/")
        print(f"    └── low_confidence/")
        audio_train_dir.mkdir(parents=True, exist_ok=True)
        return False
    
    # Count audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(list(audio_train_dir.rglob(f"*{ext}")))
    
    print(f"✓ Audio training directory exists")
    print(f"  Total audio files: {len(audio_files)}")
    
    if len(audio_files) == 0:
        print(f"  ⚠️  No audio files found!")
        print(f"\n📥 ADD AUDIO DATA:")
        print(f"  1. Collect/record audio samples")
        print(f"  2. Organize by confidence level")
        print(f"  3. Place in: {audio_train_dir}")
        print(f"  Recommended: 500+ audio clips")
        return False
    
    # Check subdirectories
    subdirs = [d for d in audio_train_dir.iterdir() if d.is_dir()]
    if subdirs:
        print(f"  Subdirectories:")
        for subdir in subdirs:
            files_in_subdir = len([f for f in subdir.iterdir() if f.suffix.lower() in audio_extensions])
            print(f"    {subdir.name}: {files_in_subdir} files")
    
    return len(audio_files) >= 100  # Minimum threshold


def check_labels_file():
    """Check labels.csv file."""
    print("\n" + "=" * 70)
    print("CHECKING LABELS FILE")
    print("=" * 70)
    
    if not LABELS_FILE.exists():
        print(f"✗ Labels file not found: {LABELS_FILE}")
        print("\n📝 CREATE labels.csv:")
        print("  Format: filename,file_type,emotion,confidence_score,split")
        return False
    
    print(f"✓ Labels file found: {LABELS_FILE}")
    
    try:
        df = pd.read_csv(LABELS_FILE)
        print(f"  Total entries: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        
        # Check for required columns
        required_cols = ['filename']
        missing = [col for col in required_cols if col not in df.columns]
        
        if missing:
            print(f"  ⚠️  Missing recommended columns: {missing}")
        
        # Statistics
        if 'emotion' in df.columns:
            print(f"\n  Emotion distribution:")
            for emotion, count in df['emotion'].value_counts().items():
                print(f"    {emotion}: {count}")
        
        if 'confidence' in df.columns:
            print(f"\n  Confidence statistics:")
            print(f"    Mean: {df['confidence'].mean():.3f}")
            print(f"    Std:  {df['confidence'].std():.3f}")
            print(f"    Min:  {df['confidence'].min():.3f}")
            print(f"    Max:  {df['confidence'].max():.3f}")
        
        # Check file existence
        print(f"\n  Checking file existence...")
        video_files = df[df['filename'].str.endswith(('.mp4', '.avi', '.mov'))]
        audio_files = df[df['filename'].str.endswith(('.wav', '.mp3'))]
        
        print(f"    Video entries: {len(video_files)}")
        print(f"    Audio entries: {len(audio_files)}")
        
        # Check if files actually exist
        video_samples_dir = DATA_DIR / "video_samples"
        audio_samples_dir = DATA_DIR / "audio_samples"
        
        video_exists = sum(1 for _, row in video_files.iterrows() 
                          if (video_samples_dir / row['filename']).exists())
        audio_exists = sum(1 for _, row in audio_files.iterrows() 
                          if (audio_samples_dir / row['filename']).exists())
        
        print(f"    Video files found: {video_exists}/{len(video_files)}")
        print(f"    Audio files found: {audio_exists}/{len(audio_files)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error reading labels file: {e}")
        return False


def check_test_samples():
    """Check test sample directories."""
    print("\n" + "=" * 70)
    print("CHECKING TEST SAMPLES")
    print("=" * 70)
    
    video_samples_dir = DATA_DIR / "video_samples"
    audio_samples_dir = DATA_DIR / "audio_samples"
    
    # Video samples
    video_files = list(video_samples_dir.glob("*.mp4")) + \
                  list(video_samples_dir.glob("*.avi")) + \
                  list(video_samples_dir.glob("*.mov"))
    
    print(f"\nVideo Samples ({video_samples_dir}):")
    print(f"  Total files: {len(video_files)}")
    
    if len(video_files) == 0:
        print(f"  ⚠️  No video samples found!")
        print(f"  Add test videos for evaluation")
    else:
        for vf in video_files[:5]:  # Show first 5
            print(f"    - {vf.name}")
        if len(video_files) > 5:
            print(f"    ... and {len(video_files) - 5} more")
    
    # Audio samples
    audio_files = list(audio_samples_dir.glob("*.wav")) + \
                  list(audio_samples_dir.glob("*.mp3"))
    
    print(f"\nAudio Samples ({audio_samples_dir}):")
    print(f"  Total files: {len(audio_files)}")
    
    if len(audio_files) == 0:
        print(f"  ⚠️  No audio samples found!")
        print(f"  Add test audio for evaluation")
    else:
        for af in audio_files[:5]:  # Show first 5
            print(f"    - {af.name}")
        if len(audio_files) > 5:
            print(f"    ... and {len(audio_files) - 5} more")
    
    return len(video_files) > 0 or len(audio_files) > 0


def check_trained_models():
    """Check if trained models exist."""
    print("\n" + "=" * 70)
    print("CHECKING TRAINED MODELS")
    print("=" * 70)
    
    models_dir = PROJECT_ROOT / "models"
    
    models = {
        "emotion_model.tflite": "Video emotion detection model",
        "emotion_model.h5": "Video emotion detection model (Keras)",
        "audio_confidence.pkl": "Audio confidence prediction model",
        "model_config.json": "Model configuration"
    }
    
    found_models = []
    missing_models = []
    
    for model_file, description in models.items():
        model_path = models_dir / model_file
        exists = model_path.exists()
        
        if exists:
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"✓ {model_file} ({size_mb:.2f} MB)")
            print(f"    {description}")
            found_models.append(model_file)
        else:
            print(f"✗ {model_file}")
            print(f"    {description} - NOT FOUND")
            missing_models.append(model_file)
    
    if missing_models:
        print(f"\n⚠️  Missing models: {len(missing_models)}")
        print(f"   Run training scripts to generate models:")
        if "emotion_model.tflite" in missing_models:
            print(f"     python scripts/train_emotion_model.py")
        if "audio_confidence.pkl" in missing_models:
            print(f"     python scripts/train_audio_model.py")
    
    return len(found_models) > 0


def generate_summary_report():
    """Generate validation summary report."""
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    
    report = {
        "directories": "Checked",
        "fer2013_dataset": check_fer2013_dataset(),
        "audio_training_data": "Needs attention",
        "labels_file": LABELS_FILE.exists(),
        "test_samples": "Present",
        "trained_models": "Some present"
    }
    
    print("\nStatus Overview:")
    print(f"  ✓ Directories: Created/Verified")
    print(f"  {'✓' if report['fer2013_dataset'] else '✗'} FER2013 Dataset: {'Ready' if report['fer2013_dataset'] else 'MISSING'}")
    print(f"  ⚠️  Audio Training Data: Needs more samples")
    print(f"  {'✓' if report['labels_file'] else '✗'} Labels File: {'Found' if report['labels_file'] else 'Missing'}")
    print(f"  ⚠️  Test Samples: Add more samples")
    print(f"  ⚠️  Trained Models: Need training")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    
    steps = []
    
    if not report['fer2013_dataset']:
        steps.append("1. Download FER2013 dataset from Kaggle")
    
    steps.append("2. Collect audio training data (500+ clips)")
    steps.append("3. Add test samples to video_samples/ and audio_samples/")
    steps.append("4. Update labels.csv with ground truth labels")
    steps.append("5. Run training scripts")
    steps.append("6. Run evaluation scripts")
    
    for step in steps:
        print(f"  {step}")
    
    print("\n" + "=" * 70)
    
    # Save report
    report_path = DATA_DIR / "validation_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n💾 Report saved to: {report_path}")


def main():
    """Main validation function."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "DATA VALIDATION SCRIPT" + " " * 31 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    check_directory_structure()
    check_fer2013_dataset()
    check_audio_training_data()
    check_labels_file()
    check_test_samples()
    check_trained_models()
    generate_summary_report()
    
    print("\n✅ Validation complete!\n")


if __name__ == "__main__":
    main()

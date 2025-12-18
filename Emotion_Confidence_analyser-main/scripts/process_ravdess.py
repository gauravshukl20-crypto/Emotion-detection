"""
Process RAVDESS Dataset
Organizes Audio files by emotion and matches with Visual data
Handles RAVDESS naming format: 03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
"""
import os
import shutil
from pathlib import Path
import pandas as pd
from collections import defaultdict
import json

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# RAVDESS Emotion Mapping
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Map to Visual folder names (standardized)
VISUAL_EMOTION_MAP = {
    'neutral': 'neutral',
    'calm': 'neutral',      # Map calm to neutral (Visual doesn't have calm)
    'happy': 'happy',
    'sad': 'sad',
    'angry': 'angry',
    'fearful': 'fear',      # Visual uses 'fear' not 'fearful'
    'disgust': 'disgust',
    'surprised': 'surprise'  # Visual uses 'surprise' not 'surprised'
}

# Confidence scoring based on intensity
INTENSITY_TO_CONFIDENCE = {
    '01': 0.65,  # Normal intensity
    '02': 0.85   # Strong intensity
}


def parse_audio_filename(filename):
    """
    Parse RAVDESS audio filename.
    Format: 03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
    
    Returns:
        dict with parsed information or None if invalid
    """
    if not filename.endswith('.wav'):
        return None
    
    # Remove emotion_ prefix if present (from copied files)
    if filename.startswith('emotion_'):
        filename = filename.replace('emotion_', '')
    if '_03-01-' in filename:
        # Format: emotion_03-01-...wav or similar_03-01-...wav
        filename = filename.split('_', 1)[1]  # Remove prefix before 03-01
    
    parts = filename.replace('.wav', '').split('-')
    
    if len(parts) != 7:
        return None
    
    try:
        modality = parts[0]  # 03 = audio-only
        channel = parts[1]    # 01 = speech
        emotion_code = parts[2]
        intensity = parts[3]
        statement = parts[4]
        repetition = parts[5]
        actor = parts[6]
        
        if emotion_code not in EMOTION_MAP:
            return None
        
        emotion_label = EMOTION_MAP[emotion_code]
        visual_emotion = VISUAL_EMOTION_MAP.get(emotion_label, emotion_label)
        confidence = INTENSITY_TO_CONFIDENCE.get(intensity, 0.75)
        
        return {
            'filename': filename,
            'emotion_code': emotion_code,
            'emotion_label': emotion_label,
            'visual_emotion': visual_emotion,
            'intensity': intensity,
            'statement': statement,
            'repetition': repetition,
            'actor': actor,
            'confidence_score': confidence
        }
    except Exception as e:
        print(f"  ⚠️  Error parsing {filename}: {e}")
        return None


def scan_audio_files():
    """Scan all audio files in Audio folder."""
    print("🔍 Scanning audio files...")
    
    audio_base = DATA_DIR / "audio_samples" / "Audio"
    
    if not audio_base.exists():
        print(f"✗ Audio folder not found: {audio_base}")
        return []
    
    all_files = []
    actor_folders = [d for d in audio_base.iterdir() if d.is_dir() and d.name.startswith('Actor_')]
    
    print(f"  Found {len(actor_folders)} actor folders")
    
    for actor_folder in actor_folders:
        audio_files = list(actor_folder.glob("*.wav"))
        all_files.extend([(str(f), actor_folder.name) for f in audio_files])
    
    print(f"  ✓ Found {len(all_files)} audio files\n")
    return all_files


def organize_audio_by_emotion(audio_files, output_dir, split='train'):
    """
    Organize audio files by emotion for training.
    
    Args:
        audio_files: List of (filepath, actor_folder) tuples
        output_dir: Output directory (e.g., data/raw/audio/train)
        split: train, val, or test
    """
    print(f"📁 Organizing audio files for {split}...")
    
    emotion_counts = defaultdict(int)
    processed = 0
    skipped = 0
    
    for audio_path, actor_folder in audio_files:
        filename = Path(audio_path).name
        parsed = parse_audio_filename(filename)
        
        if parsed is None:
            skipped += 1
            continue
        
        # Determine confidence level for folder structure
        confidence_score = parsed['confidence_score']
        if confidence_score >= 0.75:
            conf_level = 'high_confidence'
        elif confidence_score >= 0.5:
            conf_level = 'medium_confidence'
        else:
            conf_level = 'low_confidence'
        
        # Create destination directory
        dest_dir = output_dir / conf_level / parsed['emotion_label']
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy file with emotion prefix for clarity
        dest_file = dest_dir / f"{parsed['emotion_label']}_{filename}"
        
        if not dest_file.exists():
            shutil.copy2(audio_path, dest_file)
            emotion_counts[parsed['emotion_label']] += 1
            processed += 1
    
    print(f"  ✓ Processed: {processed} files")
    print(f"  ⚠️  Skipped: {skipped} files")
    print(f"\n  Emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"    {emotion:12s}: {count:4d} files")
    
    return emotion_counts, processed


def split_audio_data(audio_files):
    """
    Split audio data into train/val/test based on actor IDs.
    Standard RAVDESS split:
    - Train: Actors 1-20 (83%)
    - Val: Actors 21-22 (8%)
    - Test: Actors 23-24 (8%)
    """
    print("📊 Splitting audio data into train/val/test...")
    
    train_files = []
    val_files = []
    test_files = []
    
    for audio_path, actor_folder in audio_files:
        # Extract actor number
        actor_num = int(actor_folder.replace('Actor_', ''))
        
        if actor_num <= 20:
            train_files.append((audio_path, actor_folder))
        elif actor_num <= 22:
            val_files.append((audio_path, actor_folder))
        else:
            test_files.append((audio_path, actor_folder))
    
    print(f"  Train: {len(train_files)} files (Actors 1-20)")
    print(f"  Val:   {len(val_files)} files (Actors 21-22)")
    print(f"  Test:  {len(test_files)} files (Actors 23-24)")
    print()
    
    return train_files, val_files, test_files


def count_visual_data():
    """Count images in Visual dataset."""
    print("🔍 Scanning visual data...")
    
    visual_train = DATA_DIR / "Visual" / "train"
    visual_test = DATA_DIR / "Visual" / "test"
    
    train_counts = {}
    test_counts = {}
    
    if visual_train.exists():
        for emotion_folder in visual_train.iterdir():
            if emotion_folder.is_dir():
                count = len(list(emotion_folder.glob("*.jpg")) + list(emotion_folder.glob("*.png")))
                train_counts[emotion_folder.name] = count
    
    if visual_test.exists():
        for emotion_folder in visual_test.iterdir():
            if emotion_folder.is_dir():
                count = len(list(emotion_folder.glob("*.jpg")) + list(emotion_folder.glob("*.png")))
                test_counts[emotion_folder.name] = count
    
    print(f"  Visual Train:")
    for emotion, count in sorted(train_counts.items()):
        print(f"    {emotion:12s}: {count:5d} images")
    
    print(f"\n  Visual Test:")
    for emotion, count in sorted(test_counts.items()):
        print(f"    {emotion:12s}: {count:5d} images")
    
    return train_counts, test_counts


def create_unified_labels():
    """Create unified labels CSV for both audio and visual data."""
    print("\n📝 Creating unified labels file...")
    
    labels_data = []
    
    # Audio labels
    audio_train = DATA_DIR / "raw" / "audio" / "train"
    if audio_train.exists():
        for conf_folder in audio_train.iterdir():
            if conf_folder.is_dir():
                for emotion_folder in conf_folder.iterdir():
                    if emotion_folder.is_dir():
                        for audio_file in emotion_folder.glob("*.wav"):
                            parsed = parse_audio_filename(audio_file.name)
                            if parsed:
                                labels_data.append({
                                    'filename': audio_file.name,
                                    'file_type': 'audio',
                                    'emotion': parsed['emotion_label'],
                                    'visual_emotion': parsed['visual_emotion'],
                                    'confidence_score': parsed['confidence_score'],
                                    'intensity': parsed['intensity'],
                                    'actor': parsed['actor'],
                                    'split': 'train',
                                    'source': 'RAVDESS'
                                })
    
    # Visual labels (sample from first few files)
    visual_train = DATA_DIR / "Visual" / "train"
    if visual_train.exists():
        for emotion_folder in visual_train.iterdir():
            if emotion_folder.is_dir():
                emotion = emotion_folder.name
                for i, img_file in enumerate(list(emotion_folder.glob("*.jpg"))[:10]):  # Sample 10 per emotion
                    labels_data.append({
                        'filename': img_file.name,
                        'file_type': 'image',
                        'emotion': emotion,
                        'visual_emotion': emotion,
                        'confidence_score': 0.85,
                        'intensity': 'N/A',
                        'actor': 'N/A',
                        'split': 'train',
                        'source': 'Visual'
                    })
    
    if labels_data:
        df = pd.DataFrame(labels_data)
        labels_file = DATA_DIR / "labels_combined.csv"
        df.to_csv(labels_file, index=False)
        print(f"  ✓ Created: {labels_file}")
        print(f"  Total entries: {len(df)}")
        print(f"    Audio: {len(df[df['file_type'] == 'audio'])}")
        print(f"    Visual: {len(df[df['file_type'] == 'image'])}")
    else:
        print(f"  ⚠️  No data found to create labels")


def generate_emotion_mapping_report():
    """Generate report showing emotion mapping between audio and visual."""
    print("\n📊 Emotion Mapping Report...")
    
    print("\n  RAVDESS → Visual Emotion Mapping:")
    print("  " + "=" * 50)
    print(f"  {'Audio Emotion':<15} | {'Visual Emotion':<15}")
    print("  " + "-" * 50)
    for audio_emotion, visual_emotion in VISUAL_EMOTION_MAP.items():
        marker = "→" if audio_emotion != visual_emotion else "="
        print(f"  {audio_emotion:<15} {marker} {visual_emotion:<15}")
    
    print("\n  Note:")
    print("    '=' means exact match")
    print("    '→' means mapped to different category")
    print()


def update_training_scripts_paths():
    """Update paths in training scripts to use the new organized data."""
    print("📝 Updating training script paths...")
    
    # Update audio training script
    audio_train_script = PROJECT_ROOT / "scripts" / "train_audio_model.py"
    if audio_train_script.exists():
        print(f"  ✓ Audio training script found")
        print(f"    Update DATA_DIR to: data/raw/audio/train/")
    
    # Update emotion training script  
    emotion_train_script = PROJECT_ROOT / "scripts" / "train_emotion_model.py"
    if emotion_train_script.exists():
        print(f"  ✓ Emotion training script found")
        print(f"    Current: data/raw/fer2013/fer2013.csv")
        print(f"    Alternative: data/Visual/train/ (for image-based training)")


def save_processing_statistics():
    """Save processing statistics."""
    print("\n💾 Saving statistics...")
    
    stats = {
        "audio_processing": {
            "source": "RAVDESS Dataset",
            "format": "03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav",
            "emotion_mapping": EMOTION_MAP,
            "visual_mapping": VISUAL_EMOTION_MAP,
            "processed_date": pd.Timestamp.now().isoformat()
        },
        "visual_data": {
            "source": "Visual Dataset",
            "emotions": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
        }
    }
    
    stats_file = DATA_DIR / "ravdess_processing_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"  ✓ Saved: {stats_file}")


def main():
    """Main processing function."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "PROCESS RAVDESS DATASET" + " " * 30 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    # Show emotion mapping
    generate_emotion_mapping_report()
    
    # Scan audio files
    audio_files = scan_audio_files()
    
    if not audio_files:
        print("✗ No audio files found. Please check the Audio folder.")
        return
    
    # Split data
    train_files, val_files, test_files = split_audio_data(audio_files)
    
    # Organize audio files
    print("=" * 70)
    print("ORGANIZING AUDIO FILES")
    print("=" * 70)
    
    train_dir = DATA_DIR / "raw" / "audio" / "train"
    val_dir = DATA_DIR / "raw" / "audio" / "val"
    test_dir = DATA_DIR / "raw" / "audio" / "test"
    
    train_counts, train_processed = organize_audio_by_emotion(train_files, train_dir, 'train')
    print()
    val_counts, val_processed = organize_audio_by_emotion(val_files, val_dir, 'val')
    print()
    test_counts, test_processed = organize_audio_by_emotion(test_files, test_dir, 'test')
    
    # Count visual data
    print("\n" + "=" * 70)
    print("VISUAL DATA SUMMARY")
    print("=" * 70)
    visual_train, visual_test = count_visual_data()
    
    # Create unified labels
    create_unified_labels()
    
    # Save statistics
    save_processing_statistics()
    
    # Update training scripts info
    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)
    update_training_scripts_paths()
    
    # Final summary
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70)
    print(f"\n  Audio Files Organized:")
    print(f"    Train: {train_processed} files")
    print(f"    Val:   {val_processed} files")
    print(f"    Test:  {test_processed} files")
    
    print(f"\n  Visual Data Available:")
    print(f"    Train: {sum(visual_train.values())} images")
    print(f"    Test:  {sum(visual_test.values())} images")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("  1. Verify data organization:")
    print("     python scripts/validate_data.py")
    print()
    print("  2. Train Audio Confidence Model:")
    print("     python scripts/train_audio_model.py")
    print()
    print("  3. Train Video Emotion Model:")
    print("     python scripts/train_emotion_model.py")
    print()
    print("  4. Test combined system:")
    print("     streamlit run src/app_streamlit.py")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()

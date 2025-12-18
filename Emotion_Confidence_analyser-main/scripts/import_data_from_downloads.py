"""
Import Data from Downloads
Helper script to move data files from Downloads folder to project
"""
import os
import shutil
from pathlib import Path

# Common download locations
DOWNLOADS_FOLDER = Path.home() / "Downloads"
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def find_fer2013():
    """Find FER2013 dataset in Downloads."""
    print("🔍 Searching for FER2013 dataset in Downloads...")
    
    fer_file = DOWNLOADS_FOLDER / "fer2013.csv"
    
    if fer_file.exists():
        print(f"✓ Found: {fer_file}")
        
        # Destination
        dest_dir = DATA_DIR / "raw" / "fer2013"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / "fer2013.csv"
        
        if dest_file.exists():
            response = input(f"  File already exists at {dest_file}. Overwrite? (y/n): ")
            if response.lower() != 'y':
                print("  Skipped.")
                return False
        
        # Copy file
        print(f"  Copying to: {dest_file}")
        shutil.copy2(fer_file, dest_file)
        print(f"  ✅ FER2013 dataset copied successfully!")
        
        # Verify
        size_mb = dest_file.stat().st_size / (1024 * 1024)
        print(f"  File size: {size_mb:.2f} MB")
        
        return True
    else:
        print(f"✗ Not found: {fer_file}")
        print(f"\nPlease download FER2013 from:")
        print(f"  https://www.kaggle.com/datasets/msambare/fer2013")
        return False


def find_audio_files():
    """Find audio files in Downloads."""
    print("\n🔍 Searching for audio files in Downloads...")
    
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    audio_files = []
    
    for ext in audio_extensions:
        audio_files.extend(list(DOWNLOADS_FOLDER.glob(f"*{ext}")))
    
    if not audio_files:
        print(f"✗ No audio files found in {DOWNLOADS_FOLDER}")
        return False
    
    print(f"✓ Found {len(audio_files)} audio files:")
    for i, file in enumerate(audio_files[:10], 1):
        print(f"  {i}. {file.name}")
    if len(audio_files) > 10:
        print(f"  ... and {len(audio_files) - 10} more")
    
    print("\n📁 Where would you like to import these audio files?")
    print("  1. Training data (data/raw/audio/train/)")
    print("  2. Test samples (data/audio_samples/)")
    print("  3. Cancel")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        return import_audio_for_training(audio_files)
    elif choice == '2':
        return import_audio_for_testing(audio_files)
    else:
        print("Cancelled.")
        return False


def import_audio_for_training(audio_files):
    """Import audio files for training."""
    print("\n📊 Organize audio by confidence level:")
    print("  1. High confidence (0.7-1.0)")
    print("  2. Medium confidence (0.4-0.7)")
    print("  3. Low confidence (0.0-0.4)")
    print("  4. Mix - I'll specify for each file")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice in ['1', '2', '3']:
        conf_map = {'1': 'high_confidence', '2': 'medium_confidence', '3': 'low_confidence'}
        conf_level = conf_map[choice]
        
        dest_dir = DATA_DIR / "raw" / "audio" / "train" / conf_level
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        copied = 0
        for file in audio_files:
            dest_file = dest_dir / file.name
            if not dest_file.exists():
                shutil.copy2(file, dest_file)
                copied += 1
        
        print(f"\n✅ Copied {copied} files to {dest_dir}")
        return True
    
    elif choice == '4':
        print("\nFor each file, enter confidence level (h/m/l) or 's' to skip:")
        
        copied = {'high': 0, 'medium': 0, 'low': 0}
        conf_map = {'h': 'high_confidence', 'm': 'medium_confidence', 'l': 'low_confidence'}
        
        for file in audio_files:
            user_input = input(f"  {file.name} (h/m/l/s): ").strip().lower()
            
            if user_input in ['h', 'm', 'l']:
                conf_level = conf_map[user_input]
                dest_dir = DATA_DIR / "raw" / "audio" / "train" / conf_level
                dest_dir.mkdir(parents=True, exist_ok=True)
                
                dest_file = dest_dir / file.name
                if not dest_file.exists():
                    shutil.copy2(file, dest_file)
                    copied[user_input[0] + 'igh' if user_input == 'h' else 'medium' if user_input == 'm' else 'low'] += 1
        
        print(f"\n✅ Copied files:")
        print(f"  High: {copied['high']}")
        print(f"  Medium: {copied['medium']}")
        print(f"  Low: {copied['low']}")
        return True
    
    else:
        print("Invalid choice.")
        return False


def import_audio_for_testing(audio_files):
    """Import audio files as test samples."""
    dest_dir = DATA_DIR / "audio_samples"
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCopying to: {dest_dir}")
    
    copied = 0
    for file in audio_files:
        dest_file = dest_dir / file.name
        if not dest_file.exists():
            shutil.copy2(file, dest_file)
            copied += 1
        else:
            print(f"  Skipped (exists): {file.name}")
    
    print(f"\n✅ Copied {copied} files to test samples")
    print(f"\n⚠️  Don't forget to add entries to data/labels.csv for these files!")
    return True


def find_video_files():
    """Find video files in Downloads."""
    print("\n🔍 Searching for video files in Downloads...")
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(list(DOWNLOADS_FOLDER.glob(f"*{ext}")))
    
    if not video_files:
        print(f"✗ No video files found in {DOWNLOADS_FOLDER}")
        return False
    
    print(f"✓ Found {len(video_files)} video files:")
    for i, file in enumerate(video_files[:10], 1):
        print(f"  {i}. {file.name}")
    if len(video_files) > 10:
        print(f"  ... and {len(video_files) - 10} more")
    
    print("\n📁 Import videos as test samples?")
    response = input("  (y/n): ").strip().lower()
    
    if response == 'y':
        dest_dir = DATA_DIR / "video_samples"
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nCopying to: {dest_dir}")
        
        copied = 0
        for file in video_files:
            dest_file = dest_dir / file.name
            if not dest_file.exists():
                shutil.copy2(file, dest_file)
                copied += 1
            else:
                print(f"  Skipped (exists): {file.name}")
        
        print(f"\n✅ Copied {copied} files to test samples")
        print(f"\n⚠️  Don't forget to add entries to data/labels.csv for these files!")
        return True
    else:
        print("Skipped video import.")
        return False


def find_kaggle_downloads():
    """Find Kaggle download archives."""
    print("\n🔍 Searching for Kaggle downloads (archives)...")
    
    archives = list(DOWNLOADS_FOLDER.glob("*.zip")) + \
               list(DOWNLOADS_FOLDER.glob("*.tar.gz")) + \
               list(DOWNLOADS_FOLDER.glob("*.rar"))
    
    if not archives:
        print(f"✗ No archives found")
        return False
    
    print(f"✓ Found {len(archives)} archive files:")
    for i, file in enumerate(archives, 1):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  {i}. {file.name} ({size_mb:.1f} MB)")
    
    print("\n⚠️  Archives found. You may need to extract them first.")
    print("  Common Kaggle datasets:")
    print("    - fer2013.zip → Extract and find fer2013.csv")
    print("    - archive.zip → Check contents")
    
    response = input("\nWould you like to see extraction instructions? (y/n): ")
    if response.lower() == 'y':
        print("\n📦 To extract archives:")
        print("  1. Right-click the archive in Windows Explorer")
        print("  2. Select 'Extract All...'")
        print("  3. Extract to Downloads folder")
        print("  4. Run this script again")
    
    return False


def main():
    """Main import function."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "IMPORT DATA FROM DOWNLOADS" + " " * 27 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\n")
    
    print(f"📂 Downloads folder: {DOWNLOADS_FOLDER}")
    print(f"📂 Project data folder: {DATA_DIR}")
    print()
    
    # Check what's available
    print("=" * 70)
    print("SCANNING DOWNLOADS FOLDER")
    print("=" * 70)
    
    # Look for FER2013
    fer_found = find_fer2013()
    
    # Look for audio files
    audio_found = find_audio_files()
    
    # Look for video files
    video_found = find_video_files()
    
    # Look for archives
    archive_found = find_kaggle_downloads()
    
    print("\n" + "=" * 70)
    print("IMPORT SUMMARY")
    print("=" * 70)
    print(f"  FER2013 Dataset: {'✓ Imported' if fer_found else '✗ Not found/skipped'}")
    print(f"  Audio Files:     {'✓ Imported' if audio_found else '✗ Not found/skipped'}")
    print(f"  Video Files:     {'✓ Imported' if video_found else '✗ Not found/skipped'}")
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    
    if fer_found or audio_found:
        print("  1. Run validation: python scripts/validate_data.py")
        if audio_found:
            print("  2. Update data/labels.csv if needed")
        print(f"  3. Train models:")
        if fer_found:
            print("     python scripts/train_emotion_model.py")
        if audio_found:
            print("     python scripts/train_audio_model.py")
    else:
        print("  1. Download required datasets:")
        print("     - FER2013: https://www.kaggle.com/datasets/msambare/fer2013")
        print("  2. Collect audio samples for training")
        print("  3. Run this script again")
    
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()

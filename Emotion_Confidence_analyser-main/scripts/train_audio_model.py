"""
Train Audio Confidence Model
Trains Random Forest on extracted audio features for confidence estimation
Supports RAVDESS dataset structure
"""
import os
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
from tqdm import tqdm

# Data paths
AUDIO_RAVDESS_DIR = Path("data/audio_samples/Audio")  # Direct RAVDESS structure
AUDIO_TRAIN_DIR = Path("data/raw/audio/train")
AUDIO_VAL_DIR = Path("data/raw/audio/val")
LABELS_FILE = Path("data/labels_combined.csv")
MODEL_PATH = Path("models/audio_confidence.pkl")

# Intensity to confidence mapping (from RAVDESS)
INTENSITY_TO_CONFIDENCE = {
    '01': 0.65,  # Normal intensity
    '02': 0.85   # Strong intensity
}

def extract_features(audio_path, sr=22050):
    """Extract audio features for confidence prediction."""
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=5.0)  # Limit duration
    except Exception as e:
        print(f"⚠️ Error loading {audio_path}: {e}")
        return None

    if len(y) == 0:
        return None

    features = {}
    
    # MFCC features
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i, mfcc in enumerate(mfccs):
        features[f"mfcc_{i}_mean"] = np.mean(mfcc)
        features[f"mfcc_{i}_std"] = np.std(mfcc)
    
    # Energy features
    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)
    features["rms_variance"] = np.var(rms)
    
    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y=y)
    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)
    
    # Pitch features (simplified to avoid errors)
    try:
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) > 0:
            features["pitch_mean"] = np.mean(pitch_values)
            features["pitch_std"] = np.std(pitch_values)
            features["pitch_variance"] = np.var(pitch_values)
        else:
            features["pitch_mean"] = 0.0
            features["pitch_std"] = 0.0
            features["pitch_variance"] = 0.0
    except:
        features["pitch_mean"] = 0.0
        features["pitch_std"] = 0.0
        features["pitch_variance"] = 0.0
    
    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["spectral_centroid_mean"] = np.mean(spectral_centroid)
    features["spectral_centroid_std"] = np.std(spectral_centroid)
    
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features["spectral_rolloff_mean"] = np.mean(spectral_rolloff)
    features["spectral_rolloff_std"] = np.std(spectral_rolloff)
    
    return features

def parse_ravdess_confidence(filename):
    """Extract confidence score from RAVDESS filename."""
    try:
        # Format: emotion_03-01-02-01-01-01-01.wav
        # Extract intensity (4th component after splitting by -)
        parts = filename.replace('.wav', '').split('-')
        if len(parts) >= 4:
            intensity = parts[3]
            return INTENSITY_TO_CONFIDENCE.get(intensity, 0.75)
    except:
        pass
    return 0.75  # Default confidence

def load_audio_data_from_ravdess():
    """Load audio data directly from RAVDESS structure."""
    print("📦 Loading audio data from RAVDESS dataset...")
    
    if not AUDIO_RAVDESS_DIR.exists():
        print(f"✗ RAVDESS directory not found: {AUDIO_RAVDESS_DIR}")
        return np.array([]), np.array([]), []
    
    X, y, file_info = [], [], []
    
    # RAVDESS emotion mapping  
    EMOTION_MAP = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry', '06': 'fear', '07': 'disgust', '08': 'surprise'
    }
    
    # Intensity to confidence
    INTENSITY_TO_CONFIDENCE = {'01': 0.65, '02': 0.85}
    
    actor_folders = sorted([d for d in AUDIO_RAVDESS_DIR.iterdir() if d.is_dir() and d.name.startswith('Actor_')])
    print(f"  Found {len(actor_folders)} actor folders")
    
    for actor_folder in tqdm(actor_folders, desc="  Processing actors"):
        actor_num = int(actor_folder.name.replace('Actor_', ''))
        audio_files = list(actor_folder.glob("*.wav"))
        
        for audio_file in audio_files:
            # Parse filename: 03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
            parts = audio_file.stem.split('-')
            if len(parts) != 7:
                continue
            
            emotion_code = parts[2]
            intensity = parts[3]
            
            if emotion_code not in EMOTION_MAP:
                continue
            
            # Extract features
            features = extract_features(audio_file)
            if features is None:
                continue
            
            # Get confidence from intensity
            confidence = INTENSITY_TO_CONFIDENCE.get(intensity, 0.75)
            
            X.append(list(features.values()))
            y.append(confidence)
            file_info.append({
                'filename': audio_file.name,
                'emotion': EMOTION_MAP[emotion_code],
                'intensity': intensity,
                'actor': actor_num
            })
    
    print(f"\n  ✓ Loaded {len(X)} audio samples")
    return np.array(X), np.array(y), file_info


def load_audio_data_from_folders():
    """Load audio data from organized folder structure."""
    print("📦 Loading audio data from folders...")
    
    X, y, file_info = [], [], []
    
    # Process training data
    if AUDIO_TRAIN_DIR.exists():
        print(f"  Scanning: {AUDIO_TRAIN_DIR}")
        
        for conf_folder in AUDIO_TRAIN_DIR.iterdir():
            if conf_folder.is_dir():
                # Determine base confidence from folder name
                if 'high' in conf_folder.name:
                    base_conf = 0.80
                elif 'medium' in conf_folder.name:
                    base_conf = 0.60
                elif 'low' in conf_folder.name:
                    base_conf = 0.40
                else:
                    base_conf = 0.70
                
                for emotion_folder in conf_folder.iterdir():
                    if emotion_folder.is_dir():
                        audio_files = list(emotion_folder.glob("*.wav"))
                        
                        print(f"    {conf_folder.name}/{emotion_folder.name}: {len(audio_files)} files")
                        
                        for audio_file in tqdm(audio_files, desc=f"      Processing", leave=False):
                            features = extract_features(audio_file)
                            if features:
                                # Use RAVDESS intensity-based confidence if available
                                confidence = parse_ravdess_confidence(audio_file.name)
                                
                                X.append(list(features.values()))
                                y.append(confidence)
                                file_info.append({
                                    'filename': audio_file.name,
                                    'emotion': emotion_folder.name,
                                    'confidence_level': conf_folder.name
                                })
    
    # Process validation data if available
    if AUDIO_VAL_DIR.exists():
        print(f"  Scanning: {AUDIO_VAL_DIR}")
        
        for conf_folder in AUDIO_VAL_DIR.iterdir():
            if conf_folder.is_dir():
                if 'high' in conf_folder.name:
                    base_conf = 0.80
                elif 'medium' in conf_folder.name:
                    base_conf = 0.60
                elif 'low' in conf_folder.name:
                    base_conf = 0.40
                else:
                    base_conf = 0.70
                
                for emotion_folder in conf_folder.iterdir():
                    if emotion_folder.is_dir():
                        audio_files = list(emotion_folder.glob("*.wav"))
                        
                        for audio_file in tqdm(audio_files, desc=f"      Processing {emotion_folder.name}", leave=False):
                            features = extract_features(audio_file)
                            if features:
                                confidence = parse_ravdess_confidence(audio_file.name)
                                
                                X.append(list(features.values()))
                                y.append(confidence)
                                file_info.append({
                                    'filename': audio_file.name,
                                    'emotion': emotion_folder.name,
                                    'confidence_level': conf_folder.name
                                })
    
    print(f"\n  ✓ Loaded {len(X)} audio samples")
    return np.array(X), np.array(y), file_info

def train_audio_model():
    print("=" * 70)
    print("TRAINING AUDIO CONFIDENCE MODEL")
    print("=" * 70)
    
    # Try RAVDESS first (direct loading)
    X, y, file_info = load_audio_data_from_ravdess()
    
    # Fallback to organized folders if RAVDESS not available
    if len(X) == 0:
        print("\n⚠️ No RAVDESS data found, trying organized folders...")
        X, y, file_info = load_audio_data_from_folders()
    
    if len(X) == 0:
        print("✗ No audio data found!")
        print(f"  Please ensure audio files are in: {AUDIO_RAVDESS_DIR}")
        print(f"  OR run: python scripts/process_ravdess.py")
        return
    
    # CRITICAL FIX: Split by ACTOR, not by samples!
    # This prevents train-test contamination (same person's voice in both sets)
    print("\n🎭 Splitting data by ACTORS (avoiding contamination)...")
    
    # Get unique actors from file_info
    actors = [info['actor'] for info in file_info]
    unique_actors = sorted(set(actors))
    print(f"  Total actors: {len(unique_actors)}")
    
    # Standard RAVDESS split: Actors 1-20 train, 21-22 val, 23-24 test
    # For simplicity, we'll use: 1-20 train (83%), 21-24 test (17%)
    test_actors = [21, 22, 23, 24]
    
    train_indices = [i for i, info in enumerate(file_info) if info['actor'] not in test_actors]
    test_indices = [i for i, info in enumerate(file_info) if info['actor'] in test_actors]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    print(f"  Train: Actors 1-20 → {len(X_train)} samples")
    print(f"  Test:  Actors 21-24 → {len(X_test)} samples")
    
    # Check label distribution
    print(f"\n📊 Confidence distribution:")
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    print(f"  Train: {dict(zip(unique_train, counts_train))}")
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    print(f"  Test:  {dict(zip(unique_test, counts_test))}")

    print(f"\n🌲 Training RandomForestRegressor with AGGRESSIVE REGULARIZATION...")
    print(f"  Strategy: Extreme simplification (only 2 target values exist)")
    print(f"  Note: 0.65 (normal) and 0.85 (strong) - almost a classification problem")
    
    # EXTREME regularization since we only have 2 target values
    model = RandomForestRegressor(
        n_estimators=50,         # Reduced from 100
        max_depth=5,             # Reduced from 10 - VERY shallow trees!
        min_samples_split=50,    # Increased from 20 - require many samples
        min_samples_leaf=25,     # Increased from 10 - large leaves
        max_features=0.3,        # Use only 30% features (was 0.5)
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train, y_train)

    # Evaluate
    print(f"\n📊 Evaluating model...")
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, train_preds)
    test_mae = mean_absolute_error(y_test, test_preds)
    train_r2 = r2_score(y_train, train_preds)
    test_r2 = r2_score(y_test, test_preds)
    
    print(f"\n  Training Performance:")
    print(f"    MAE: {train_mae:.4f}")
    print(f"    R²:  {train_r2:.4f}")
    
    print(f"\n  Test Performance:")
    print(f"    MAE: {test_mae:.4f}")
    print(f"    R²:  {test_r2:.4f}")
    
    # Check for overfitting
    r2_gap = train_r2 - test_r2
    mae_ratio = test_mae / train_mae if train_mae > 0 else 1.0
    
    print(f"\n  Overfitting Analysis:")
    print(f"    R² Gap: {r2_gap:.4f} ({'✅ GOOD' if r2_gap < 0.15 else '⚠️ OVERFITTING' if r2_gap < 0.30 else '❌ SEVERE OVERFITTING'})")
    print(f"    MAE Ratio (test/train): {mae_ratio:.2f}x ({'✅ GOOD' if mae_ratio < 1.5 else '⚠️ WARNING' if mae_ratio < 2.0 else '❌ SEVERE'})")
    
    if r2_gap > 0.30 or mae_ratio > 2.0:
        print(f"\n  ⚠️  WARNING: Severe overfitting detected!")
        print(f"      - Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f} (gap: {r2_gap:.4f})")
        print(f"      - Train MAE: {train_mae:.4f}, Test MAE: {test_mae:.4f} ({mae_ratio:.2f}x)")
        print(f"      Consider:")
        print(f"        1. More regularization (increase min_samples_split/leaf)")
        print(f"        2. Reduce model complexity (decrease max_depth, n_estimators)")
        print(f"        3. More training data from diverse actors")
    elif test_r2 > 0.70:
        print(f"\n  ✅ Model generalization is GOOD!")
    else:
        print(f"\n  ℹ️  Model is acceptable but could be improved")
    
    # Feature importance
    feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
    importances = model.feature_importances_
    top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\n  Top 10 Important Features:")
    for feat, imp in top_features:
        print(f"    {feat}: {imp:.4f}")

    # Save model
    print(f"\n💾 Saving model...")
    MODEL_PATH.parent.mkdir(exist_ok=True, parents=True)
    
    model_data = {
        "model": model,
        "feature_names": feature_names,
        "performance": {
            "train_mae": train_mae,
            "test_mae": test_mae,
            "train_r2": train_r2,
            "test_r2": test_r2
        }
    }
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    
    print(f"  ✓ Saved: {MODEL_PATH}")
    print(f"\n✅ Training complete!")
    print("=" * 70)

if __name__ == "__main__":
    train_audio_model()

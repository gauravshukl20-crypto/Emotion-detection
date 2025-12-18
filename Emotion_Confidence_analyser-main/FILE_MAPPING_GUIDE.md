# Complete File Mapping Guide

## Overview
This guide shows the exact mapping between your data files and how they're used in the project.

---

## 📁 File Organization Map

### Source Data (Original)
```
data/
├── audio_samples/Audio/                    # Original RAVDESS audio
│   ├── Actor_01/ to Actor_24/              # 24 actor folders
│   │   └── *.wav files                     # 60 files per actor
│   │                                       # Format: 03-01-<emotion>-<intensity>-<statement>-<repetition>-<actor>.wav
│   └── Total: 1,440 files
│
└── Visual/                                 # Original Visual dataset
    ├── train/                              # Training images
    │   ├── angry/      → 3,995 images
    │   ├── disgust/    → 436 images
    │   ├── fear/       → 4,097 images
    │   ├── happy/      → 7,215 images
    │   ├── neutral/    → 4,965 images
    │   ├── sad/        → 4,830 images
    │   └── surprise/   → 3,171 images
    └── test/                               # Test images
        └── (same structure, 6,682 images)
```

### Processed Data (Organized for Training)
```
data/raw/audio/
├── train/                                  # 1,200 files (Actors 1-20)
│   ├── high_confidence/                    # Intensity = 02 (strong)
│   │   ├── angry/      → 80 files
│   │   ├── calm/       → 80 files
│   │   ├── disgust/    → 80 files
│   │   ├── fearful/    → 80 files
│   │   ├── happy/      → 80 files
│   │   ├── neutral/    → 40 files
│   │   ├── sad/        → 80 files
│   │   └── surprised/  → 80 files
│   ├── medium_confidence/                  # Intensity = 01 (normal)
│   │   └── (same structure)
│   └── low_confidence/                     # Edge cases
│       └── (same structure)
│
├── val/                                    # 120 files (Actors 21-22)
│   └── (same structure as train)
│
└── test/                                   # 120 files (Actors 23-24)
    └── (same structure as train)
```

---

## 🎯 Training Script Mappings

### 1. Audio Confidence Model (`train_audio_model.py`)

**Input:**
```python
AUDIO_TRAIN_DIR = "data/raw/audio/train"
AUDIO_VAL_DIR = "data/raw/audio/val"
```

**Reads:**
- All `.wav` files from train/val directories
- Organized by: confidence_level/emotion/files

**Processes:**
- Parses filename to extract intensity → confidence score
- Extracts 40+ audio features per file
- Maps: high_confidence → 0.85, medium_confidence → 0.65

**Output:**
```python
MODEL_PATH = "models/audio_confidence.pkl"
```

**Features Extracted:**
- 26 MFCC features (13 mean + 13 std)
- 3 RMS energy features
- 2 ZCR features
- 3 Pitch features (mean, std, variance)
- 6 Spectral features (centroid, rolloff)

---

### 2. Video Emotion Model (`train_emotion_model.py`)

**Input (Priority Order):**
1. `data/raw/fer2013/fer2013.csv` (if exists)
2. `data/Visual/train/` (fallback)
3. `data/Visual/test/`

**Current Configuration:**
```python
VISUAL_TRAIN_PATH = "data/Visual/train"
VISUAL_TEST_PATH = "data/Visual/test"
```

**Reads:**
- All `.jpg` and `.png` files from emotion folders
- Maps folder names to emotion indices (0-6)

**Emotion Index Mapping:**
```python
{
    'angry': 0,      # Visual: angry    → Index 0
    'disgust': 1,    # Visual: disgust  → Index 1
    'fear': 2,       # Visual: fear     → Index 2
    'happy': 3,      # Visual: happy    → Index 3
    'neutral': 4,    # Visual: neutral  → Index 4
    'sad': 5,        # Visual: sad      → Index 5
    'surprise': 6    # Visual: surprise → Index 6
}
```

**Processing:**
- Loads images as grayscale
- Resizes to 48x48
- Normalizes to 0-1
- Applies data augmentation (rotation, shift, flip)

**Output:**
```python
models/emotion_model.h5         # Keras format
models/emotion_model.tflite     # TensorFlow Lite (quantized)
```

---

## 🔗 Audio-Visual Emotion Mapping

### How Emotions Are Matched

```
RAVDESS Audio File                Visual Dataset Folder
──────────────────                ─────────────────────
03-01-05-02-01-01-01.wav         ──────┐
       │                                │
       └─ emotion code: 05 = angry     ├──→ Visual/train/angry/
                                        │
03-01-03-01-01-01-02.wav         ──────┤
       │                                │
       └─ emotion code: 03 = happy     ├──→ Visual/train/happy/
                                        │
03-01-06-02-01-01-03.wav         ──────┤
       │                                │
       └─ emotion code: 06 = fearful   ├──→ Visual/train/fear/
                                        │
03-01-02-01-01-01-04.wav         ──────┘
       │
       └─ emotion code: 02 = calm      ──→ Visual/train/neutral/
                                           (merged with neutral)
```

### Mapping Table

| RAVDESS Code | Audio Emotion | Visual Folder | Notes |
|--------------|---------------|---------------|-------|
| 01 | neutral | neutral | Exact match |
| 02 | calm | neutral | Merged (Visual has no "calm") |
| 03 | happy | happy | Exact match |
| 04 | sad | sad | Exact match |
| 05 | angry | angry | Exact match |
| 06 | fearful | fear | Name differs |
| 07 | disgust | disgust | Exact match |
| 08 | surprised | surprise | Name differs |

---

## 📝 Labels File Structure

### `data/labels_combined.csv`

**Created by:** `scripts/process_ravdess.py`

**Structure:**
```csv
filename,file_type,emotion,visual_emotion,confidence_score,intensity,actor,split,source
angry_03-01-05-02-01-01-01.wav,audio,angry,angry,0.85,02,01,train,RAVDESS
happy_03-01-03-01-01-01-02.wav,audio,happy,happy,0.65,01,02,train,RAVDESS
im1.jpg,image,happy,happy,0.85,N/A,N/A,train,Visual
```

**Columns:**
- `filename`: Original or processed filename
- `file_type`: audio | image
- `emotion`: Original emotion label
- `visual_emotion`: Mapped emotion for visual consistency
- `confidence_score`: Numeric confidence (0-1)
- `intensity`: RAVDESS intensity code
- `actor`: Actor ID (for audio only)
- `split`: train | val | test
- `source`: RAVDESS | Visual

---

## 🔄 Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    SOURCE DATA                               │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Audio: data/audio_samples/Audio/Actor_*/                   │
│  └─ 1,440 .wav files (RAVDESS format)                       │
│                                                              │
│  Visual: data/Visual/train/ and test/                       │
│  └─ 35,391 .jpg/.png files (7 emotion folders)              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ↓
┌─────────────────────────────────────────────────────────────┐
│              PROCESSING (process_ravdess.py)                 │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Parse audio filenames                                   │
│  2. Extract emotion, intensity, actor                       │
│  3. Map emotions to visual categories                       │
│  4. Organize by confidence/emotion                          │
│  5. Split by actor ID (train/val/test)                      │
│  6. Create unified labels                                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                 ORGANIZED DATA                               │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  data/raw/audio/train/                                      │
│  └─ high/medium/low_confidence/emotion/files                │
│                                                              │
│  data/Visual/ (unchanged)                                   │
│  └─ train/test/emotion/files                                │
│                                                              │
│  data/labels_combined.csv                                   │
│  └─ Unified labels for both modalities                      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                  TRAINING                                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  train_audio_model.py                                       │
│  ├─ Reads: data/raw/audio/train/                            │
│  ├─ Extracts: 40+ audio features                            │
│  ├─ Trains: Random Forest                                   │
│  └─ Outputs: models/audio_confidence.pkl                    │
│                                                              │
│  train_emotion_model.py                                     │
│  ├─ Reads: data/Visual/train/                               │
│  ├─ Preprocesses: Resize, normalize, augment                │
│  ├─ Trains: MobileNetV2 CNN                                 │
│  └─ Outputs: models/emotion_model.tflite                    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                          │
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                 INFERENCE                                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  src/video_emotion.py                                       │
│  └─ Uses: models/emotion_model.tflite                       │
│                                                              │
│  src/audio_confidence.py                                    │
│  └─ Uses: models/audio_confidence.pkl                       │
│                                                              │
│  src/combined_inference.py                                  │
│  └─ Combines both models                                    │
│                                                              │
│  src/app_streamlit.py                                       │
│  └─ Web interface for testing                               │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎬 Usage Examples

### Training Audio Model

```bash
python scripts/train_audio_model.py
```

**What happens:**
1. Scans `data/raw/audio/train/` recursively
2. For each .wav file:
   - Loads audio with librosa
   - Extracts 40+ features
   - Gets confidence from filename intensity
3. Trains Random Forest on features → confidence
4. Saves to `models/audio_confidence.pkl`

### Training Video Model

```bash
python scripts/train_emotion_model.py
```

**What happens:**
1. Scans `data/Visual/train/` folders
2. For each emotion folder:
   - Loads all images
   - Converts to grayscale
   - Resizes to 48x48
   - Assigns emotion label
3. Trains MobileNetV2 on images → emotions
4. Converts to TFLite INT8
5. Saves to `models/emotion_model.tflite`

### Running Inference

```python
# Video emotion
from src.video_emotion import VideoEmotionDetector
detector = VideoEmotionDetector(model_path="models/emotion_model.tflite")
result = detector.process_frame(frame)
# Output: {'emotion': 'happy', 'confidence': 0.89, ...}

# Audio confidence
from src.audio_confidence import AudioConfidenceDetector
detector = AudioConfidenceDetector(model_path="models/audio_confidence.pkl")
result = detector.process_audio_chunk(audio)
# Output: {'audio_confidence': 0.85, ...}
```

---

## 📊 File Count Summary

```
SOURCE DATA:
├── Audio files:     1,440 (.wav)
└── Visual images:  35,391 (.jpg/.png)

ORGANIZED DATA:
├── Audio train:     1,200 files
├── Audio val:         120 files
├── Audio test:        120 files
├── Visual train:   28,709 images
└── Visual test:     6,682 images

LABELS:
└── Combined:        1,270 entries (sample)

MODELS (after training):
├── audio_confidence.pkl
├── emotion_model.h5
└── emotion_model.tflite
```

---

## ✅ Verification Commands

### Check Audio Organization
```bash
# Count files in train set
dir data\raw\audio\train\high_confidence\happy\*.wav

# Check all emotions
dir data\raw\audio\train\high_confidence

# Count total
(Get-ChildItem data\raw\audio\train -Recurse -Filter *.wav).Count
```

### Check Visual Data
```bash
# Count happy training images
(Get-ChildItem data\Visual\train\happy).Count

# List all emotion folders
dir data\Visual\train
```

### Verify Labels
```bash
# View labels file
Get-Content data\labels_combined.csv | Select-Object -First 10
```

---

## 🔍 Troubleshooting

### Issue: "No audio files found"
**Check:**
```bash
dir data\audio_samples\Audio\Actor_01
```
**Solution:** Ensure RAVDESS audio files are in correct location

### Issue: "Visual folder not found"
**Check:**
```bash
dir data\Visual\train
```
**Solution:** Ensure Visual dataset is extracted properly

### Issue: "Emotion mismatch"
**Check:** `data/ravdess_processing_stats.json`
**Solution:** Review emotion mapping in `scripts/process_ravdess.py`

---

**Last Updated:** After RAVDESS processing complete
**Version:** 1.0

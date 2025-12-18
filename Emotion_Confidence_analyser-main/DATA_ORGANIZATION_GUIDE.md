# Data Organization Guide for Emotion-Confidence-Analyzer

## 📊 Current Analysis Summary

After analyzing your project files, here's a comprehensive guide on how to organize your data for training and testing models.

---

## 🗂️ Recommended Data Structure

```
data/
├── raw/                          # Original, unprocessed data
│   ├── fer2013/                 # FER2013 emotion dataset
│   │   └── fer2013.csv          # Required for video emotion training
│   ├── videos/                  # Raw video files
│   │   ├── train/               # Training videos
│   │   ├── val/                 # Validation videos
│   │   └── test/                # Test videos
│   └── audio/                   # Raw audio files
│       ├── train/               # Training audio
│       ├── val/                 # Validation audio
│       └── test/                # Test audio
│
├── processed/                    # Preprocessed data (generated)
│   ├── video_frames/            # Extracted video frames
│   ├── face_crops/              # Cropped face images
│   └── audio_features/          # Extracted audio features (.npy)
│
├── video_samples/                # Sample videos for demo/testing
│   ├── sample_video_1.mp4
│   ├── sample_video_2.mp4
│   └── ...
│
├── audio_samples/                # Sample audio for demo/testing
│   ├── sample_audio_1.wav
│   ├── sample_audio_2.wav
│   └── ...
│
├── labels.csv                    # Unified labels file (see format below)
└── README.md                     # Data documentation

```

---

## 📋 Labels File Format

### Current Format (labels.csv)
```csv
filename,emotion,confidence,notes
sample_video_1.mp4,happy,0.85,Clear facial expressions
sample_audio_1.wav,high,0.88,Clear speech with confidence
```

### **RECOMMENDED Enhanced Format**
```csv
filename,file_type,emotion,confidence_score,confidence_label,duration_sec,quality,split,notes
video_001.mp4,video,happy,0.85,high,5.2,good,train,Clear facial expressions
video_002.mp4,video,sad,0.72,medium,4.8,medium,train,Low lighting
video_003.mp4,video,angry,0.91,high,6.1,good,val,High quality
audio_001.wav,audio,neutral,0.88,high,3.5,good,train,Clear speech
audio_002.wav,audio,neutral,0.62,medium,4.2,medium,train,Background noise
audio_003.wav,audio,neutral,0.34,low,2.8,poor,test,Hesitant speech
combined_001.mp4,combined,happy,0.89,high,5.0,good,train,Video with audio
```

**Column Descriptions:**
- `filename`: File name (should match files in directories)
- `file_type`: video | audio | combined
- `emotion`: angry | disgusted | fearful | happy | neutral | sad | surprised
- `confidence_score`: Float 0.0-1.0 (ground truth confidence)
- `confidence_label`: low | medium | high (optional category)
- `duration_sec`: Duration in seconds
- `quality`: poor | medium | good (recording quality)
- `split`: train | val | test (for automatic splitting)
- `notes`: Any additional information

---

## 🎯 Dataset Requirements by Model

### 1. **Video Emotion Model** (`train_emotion_model.py`)

**Primary Dataset: FER2013**
- **Location**: `data/raw/fer2013/fer2013.csv`
- **Format**: CSV with columns: `emotion`, `pixels`, `Usage`
- **Download**: [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
- **Size**: ~35,000 48x48 grayscale face images
- **Emotions**: 7 classes (angry, disgusted, fearful, happy, neutral, sad, surprised)

**Alternative: Custom Video Dataset**
```
data/raw/videos/
├── train/
│   ├── angry/
│   │   ├── video_001.mp4
│   │   └── video_002.mp4
│   ├── happy/
│   ├── sad/
│   ├── neutral/
│   ├── surprised/
│   ├── fearful/
│   └── disgusted/
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

**Recommended Split:**
- Training: 70% (~24,500 samples)
- Validation: 15% (~5,250 samples)
- Testing: 15% (~5,250 samples)

---

### 2. **Audio Confidence Model** (`train_audio_model.py`)

**Required Structure:**
```
data/raw/audio/
├── train/
│   ├── high_confidence/
│   │   ├── audio_001.wav
│   │   ├── audio_002.wav
│   │   └── ...
│   ├── medium_confidence/
│   └── low_confidence/
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

**File Requirements:**
- Format: WAV (preferred) or MP3
- Sample Rate: 22050 Hz (configurable)
- Duration: 2-10 seconds per clip
- Quality: Clear speech, minimal background noise

**Minimum Dataset Size:**
- Training: 500+ audio clips (more is better)
- Validation: 100+ clips
- Testing: 100+ clips

**Labels File Entry Example:**
```csv
audio_train_001.wav,audio,neutral,0.88,high,3.5,good,train,Professional speech
audio_train_002.wav,audio,neutral,0.45,low,4.2,medium,train,Hesitant with pauses
```

---

## 🔄 Data Preparation Workflow

### Step 1: Download/Collect Data

**For Video Emotion Model:**
```bash
# Download FER2013 from Kaggle
# Place fer2013.csv in data/raw/fer2013/

# Or use the download script
python scripts/download_models.py
```

**For Audio Confidence Model:**
```bash
# Collect or record audio samples
# Organize into confidence categories
# Ensure proper labeling
```

### Step 2: Organize Data
```bash
# Move files to appropriate directories
data/raw/fer2013/fer2013.csv          # For emotion training
data/raw/audio/train/...               # For audio training
data/video_samples/...                 # For testing video pipeline
data/audio_samples/...                 # For testing audio pipeline
```

### Step 3: Create/Update Labels File
```bash
# Update data/labels.csv with your data
# Include all test samples with ground truth labels
```

### Step 4: Validate Data
```bash
# Check file paths and labels
python scripts/validate_data.py  # (Create this script)
```

---

## 🛠️ Recommended Data Preprocessing Scripts

### Create: `scripts/prepare_data.py`
```python
"""
Data Preparation Script
- Validates file paths
- Checks label consistency
- Splits data into train/val/test
- Generates statistics
"""
```

### Create: `scripts/validate_data.py`
```python
"""
Data Validation Script
- Checks if files exist
- Validates audio/video formats
- Verifies label distributions
- Reports missing data
"""
```

### Create: `scripts/augment_data.py`
```python
"""
Data Augmentation Script
- Video: rotation, brightness, contrast
- Audio: time stretch, pitch shift, noise addition
"""
```

---

## 📊 Data Statistics to Track

Create a `data/data_stats.json` file:
```json
{
  "video_emotion": {
    "total_samples": 35000,
    "train": 24500,
    "val": 5250,
    "test": 5250,
    "emotion_distribution": {
      "angry": 4953,
      "disgusted": 547,
      "fearful": 5121,
      "happy": 8989,
      "neutral": 6198,
      "sad": 6077,
      "surprised": 4002
    }
  },
  "audio_confidence": {
    "total_samples": 700,
    "train": 490,
    "val": 105,
    "test": 105,
    "confidence_distribution": {
      "low": 200,
      "medium": 250,
      "high": 250
    }
  }
}
```

---

## 🚀 Quick Start Guide

### For Training Video Emotion Model:

1. **Download FER2013:**
   ```bash
   # Go to: https://www.kaggle.com/datasets/msambare/fer2013
   # Download fer2013.csv
   # Place in: data/raw/fer2013/fer2013.csv
   ```

2. **Train Model:**
   ```bash
   python scripts/train_emotion_model.py
   ```

3. **Output:**
   - `models/emotion_model.h5`
   - `models/emotion_model.tflite`

### For Training Audio Confidence Model:

1. **Prepare Audio Data:**
   ```bash
   # Organize audio files in data/raw/audio/
   # Create labels in data/labels.csv
   ```

2. **Train Model:**
   ```bash
   python scripts/train_audio_model.py
   ```

3. **Output:**
   - `models/audio_confidence.pkl`

### For Testing/Evaluation:

1. **Place Test Samples:**
   ```bash
   # Videos: data/video_samples/
   # Audio: data/audio_samples/
   # Update: data/labels.csv
   ```

2. **Run Evaluation:**
   ```bash
   # Video model
   python tests/evaluate_video_model.py
   
   # Audio model
   python tests/evaluate_audio_model.py
   
   # Combined
   python tests/evaluate_combined.py
   ```

---

## 📁 Where to Put Different Types of Data

| Data Type | Location | Purpose | Format |
|-----------|----------|---------|--------|
| **Training - Emotion** | `data/raw/fer2013/fer2013.csv` | Train video emotion model | CSV |
| **Training - Audio** | `data/raw/audio/train/` | Train audio confidence | WAV/MP3 |
| **Validation** | `data/raw/*/val/` | Model validation | Same as train |
| **Test Samples** | `data/video_samples/`, `data/audio_samples/` | Testing pipeline | MP4, WAV |
| **Ground Truth Labels** | `data/labels.csv` | Evaluation labels | CSV |
| **Processed Features** | `data/processed/` | Cached features | NPY, PKL |
| **Demo Data** | `data/video_samples/`, `data/audio_samples/` | Streamlit demos | MP4, WAV |

---

## ⚠️ Current Gaps & Recommendations

### Issues Identified:
1. ✗ **Empty directories**: `data/audio_samples/` and `data/video_samples/` are empty
2. ✗ **Missing FER2013**: Required for emotion model training
3. ✗ **Limited labels**: Only 10 sample entries in `labels.csv`
4. ✗ **No train/val/test split**: Data organization needs train/val/test structure

### Immediate Actions:

1. **Download FER2013 Dataset**
   - Source: Kaggle
   - Place in: `data/raw/fer2013/fer2013.csv`
   - Required for: `train_emotion_model.py`

2. **Collect Audio Training Data**
   - Minimum: 500-1000 audio clips
   - Categories: low/medium/high confidence
   - Place in: `data/raw/audio/train/`

3. **Add Test Samples**
   - Video: 10-20 test videos in `data/video_samples/`
   - Audio: 10-20 test audio in `data/audio_samples/`
   - Update: `data/labels.csv` with ground truth

4. **Create Validation Scripts**
   ```bash
   # Create these helper scripts
   scripts/validate_data.py
   scripts/prepare_data.py
   scripts/split_dataset.py
   ```

---

## 🎓 Best Practices

1. **Always keep raw data immutable** - Store in `data/raw/`
2. **Document data sources** - Update `data/README.md`
3. **Version control labels** - Track changes to `labels.csv`
4. **Backup your data** - Use external storage/cloud
5. **Balance your datasets** - Equal samples per class
6. **Quality over quantity** - Good labels > many samples
7. **Track experiments** - Log which data version was used

---

## 📚 Additional Resources

- **FER2013**: https://www.kaggle.com/datasets/msambare/fer2013
- **RAVDESS** (Audio-Visual): https://zenodo.org/record/1188976
- **CREMA-D** (Audio-Visual): https://github.com/CheyneyComputerScience/CREMA-D
- **Audio Augmentation**: `audiomentations` library
- **Video Augmentation**: `albumentations` library

---

## ✅ Checklist

### For Video Emotion Model:
- [ ] Download FER2013 dataset
- [ ] Place in `data/raw/fer2013/fer2013.csv`
- [ ] Verify file format (emotion, pixels, Usage columns)
- [ ] Run `train_emotion_model.py`
- [ ] Check output: `models/emotion_model.tflite`

### For Audio Confidence Model:
- [ ] Collect/record audio samples (500+ clips)
- [ ] Organize by confidence level
- [ ] Create labels in `data/labels.csv`
- [ ] Place in `data/raw/audio/train/`
- [ ] Run `train_audio_model.py`
- [ ] Check output: `models/audio_confidence.pkl`

### For Testing/Evaluation:
- [ ] Add test videos to `data/video_samples/`
- [ ] Add test audio to `data/audio_samples/`
- [ ] Update `data/labels.csv` with ground truth
- [ ] Run evaluation scripts
- [ ] Review results in `docs/`

---

## 🆘 Need Help?

If you need assistance:
1. Check `data/README.md` for dataset documentation
2. Review training scripts for data format requirements
3. Run evaluation scripts in demo mode (generates synthetic data)
4. Check logs for specific file/format issues

---

**Last Updated**: Generated for project analysis
**Version**: 1.0

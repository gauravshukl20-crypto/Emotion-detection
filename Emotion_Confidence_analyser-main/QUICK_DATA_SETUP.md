# Quick Data Setup Guide

## 🚀 Quick Start - 3 Steps to Get Your Data Ready

### Step 1: Prepare Directory Structure
```bash
python scripts/prepare_data.py
```
This creates all necessary folders and template files.

---

### Step 2: Add Your Data

#### For **Video Emotion Model** (REQUIRED):
**Option A: Download FER2013 (Recommended)**
1. Go to: https://www.kaggle.com/datasets/msambare/fer2013
2. Download `fer2013.csv`
3. Place in: `data/raw/fer2013/fer2013.csv`

**Option B: Use Your Own Videos**
```
data/raw/videos/train/
├── angry/
├── happy/
├── sad/
├── neutral/
├── surprised/
├── fearful/
└── disgusted/
```

#### For **Audio Confidence Model** (REQUIRED):
```
data/raw/audio/train/
├── high_confidence/    # 0.7-1.0 confidence
│   ├── audio_001.wav
│   └── ...
├── medium_confidence/  # 0.4-0.7 confidence
│   ├── audio_020.wav
│   └── ...
└── low_confidence/     # 0.0-0.4 confidence
    ├── audio_040.wav
    └── ...
```

**Minimum requirement**: 500 audio clips total (more is better!)

#### For **Testing/Demo** (OPTIONAL):
```
data/video_samples/
├── test_video_1.mp4
└── test_video_2.mp4

data/audio_samples/
├── test_audio_1.wav
└── test_audio_2.wav
```

Update `data/labels.csv`:
```csv
filename,file_type,emotion,confidence_score,split,notes
test_video_1.mp4,video,happy,0.85,test,Clear expressions
test_audio_1.wav,audio,neutral,0.88,test,Clear speech
```

---

### Step 3: Validate Your Data
```bash
python scripts/validate_data.py
```
This checks everything is in place.

---

## 📝 Data Requirements Summary

| Component | Data Needed | Location | Min. Size |
|-----------|-------------|----------|-----------|
| **Video Emotion** | FER2013 CSV | `data/raw/fer2013/fer2013.csv` | 35K images |
| **Audio Confidence** | Audio clips | `data/raw/audio/train/` | 500+ clips |
| **Testing** | Test samples | `data/video_samples/`, `data/audio_samples/` | 10+ each |
| **Labels** | Ground truth | `data/labels.csv` | As needed |

---

## 🎯 Training Workflow

### Train Video Emotion Model:
```bash
# 1. Ensure FER2013 is in place
python scripts/validate_data.py

# 2. Train model
python scripts/train_emotion_model.py

# 3. Output: models/emotion_model.tflite
```

### Train Audio Confidence Model:
```bash
# 1. Ensure audio data is organized
python scripts/validate_data.py

# 2. Train model
python scripts/train_audio_model.py

# 3. Output: models/audio_confidence.pkl
```

### Evaluate Models:
```bash
# Video model
python tests/evaluate_video_model.py

# Audio model
python tests/evaluate_audio_model.py

# Combined analysis
python tests/evaluate_combined.py
```

---

## 🔍 Troubleshooting

### "FER2013 not found"
- Download from: https://www.kaggle.com/datasets/msambare/fer2013
- Place in: `data/raw/fer2013/fer2013.csv`
- Must have columns: `emotion`, `pixels`, `Usage`

### "No audio training data"
- Add at least 500 audio clips
- Organize by confidence level (high/medium/low)
- Supported formats: WAV, MP3
- Recommended: 22050 Hz sample rate

### "Test samples not found"
- Add videos to `data/video_samples/`
- Add audio to `data/audio_samples/`
- Update `data/labels.csv` with entries
- At least 5-10 samples recommended

### "Labels file error"
- Check CSV format (comma-separated)
- Required column: `filename`
- Check file paths match actual files
- Use template: `python scripts/prepare_data.py`

---

## 📊 Check Your Setup Status

```bash
# Quick validation
python scripts/validate_data.py

# View statistics
python scripts/prepare_data.py
```

---

## 🎓 Best Practices

1. **Always backup your data** before making changes
2. **Keep raw data separate** from processed data
3. **Document your data sources** in notes
4. **Balance your datasets** across classes
5. **Validate before training** to catch issues early
6. **Track which data version** was used for each model

---

## 📦 Sample Data Sources

### Public Datasets:
- **FER2013**: https://www.kaggle.com/datasets/msambare/fer2013
- **RAVDESS**: https://zenodo.org/record/1188976 (audio-visual emotions)
- **CREMA-D**: https://github.com/CheyneyComputerScience/CREMA-D (audio-visual)
- **EmoDB**: http://emodb.bilderbar.info/ (German emotional speech)

### Recording Your Own:
- Use consistent environment (lighting, background)
- Good quality microphone (for audio)
- Stable camera (for video)
- Clear labeling/annotation
- Multiple annotators for validation

---

## ⚡ Common Commands

```bash
# Setup
python scripts/prepare_data.py          # Create structure
python scripts/validate_data.py         # Check everything

# Training
python scripts/train_emotion_model.py   # Train video model
python scripts/train_audio_model.py     # Train audio model

# Testing
python tests/evaluate_video_model.py    # Test video model
python tests/evaluate_audio_model.py    # Test audio model
python tests/evaluate_combined.py       # Test combined

# Run app
streamlit run src/app_streamlit.py      # Launch web interface
```

---

## 📞 Need Help?

1. Run validation: `python scripts/validate_data.py`
2. Check `data/validation_report.json` for details
3. Review `DATA_ORGANIZATION_GUIDE.md` for comprehensive info
4. Check error messages for specific issues

---

**Last Updated**: Auto-generated
**Version**: 1.0

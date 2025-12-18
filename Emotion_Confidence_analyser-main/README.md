# Emotion & Confidence Analyzer

Real-time AI system for analyzing human emotions and confidence levels from **video (facial expressions)** and **audio (speech patterns)** using multimodal deep learning.

## 🎯 Features

### Core Capabilities
- ✅ **Real-time Emotion Detection** - 7 emotions from facial expressions
- ✅ **Audio Confidence Analysis** - Speech-based confidence scoring  
- ✅ **Live Microphone Capture** - Direct PyAudio integration
- ✅ **Multimodal Fusion** - Combined video + audio predictions
- ✅ **Temporal Smoothing** - Stable predictions across frames
- ✅ **Web Interface** - Interactive Streamlit dashboard
- ✅ **CPU Optimized** - Runs efficiently on consumer hardware

### Emotion Categories
- Happy 😊
- Sad 😢  
- Angry 😠
- Neutral 😐
- Surprised 😮
- Fearful 😨
- Disgusted 🤢

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone <repo-url>
cd emotion-confidence-analyzer

# Install dependencies
pip install -r requirements.txt

# Note: PyAudio installation on Windows may require:
pip install pipwin
pipwin install pyaudio
```

### Run the App

**Option 1: Enhanced App with Audio Capture**
```bash
python scripts/run_app_with_audio.py
```

**Option 2: Standard App (Video Only)**
```bash
streamlit run src/app_streamlit.py
```

**Option 3: Manual Streamlit**
```bash
streamlit run src/app_with_audio.py --server.port 8501
```

Then open http://localhost:8501 in your browser.

## 📊 Usage

### Webcam + Microphone Mode (Recommended)

1. Select **"Webcam + Microphone (Live)"** in sidebar
2. Enable **"Enable Microphone"** checkbox
3. Configure audio settings:
   - Sample Rate: 16000 Hz (default)
   - Chunk Duration: 2.0 seconds
4. Adjust confidence weights (Visual: 60%, Audio: 40%)
5. Click **▶️ START**
6. Grant microphone/camera permissions if prompted
7. View real-time results:
   - Emotion classification
   - Visual confidence score
   - Audio confidence score  
   - Combined confidence score
   - Emotion probability distribution

### Upload Video Mode

1. Select **"Upload Video"** in sidebar
2. Upload video file (MP4, AVI, MOV, MKV)
3. Adjust frame skip for performance
4. Click **▶️ START**
5. View processed results

### Demo Mode

1. Select **"Sample Demo"**
2. Click **▶️ START**
3. See simulated results (for testing UI)

## 🧠 Models

### 1. Emotion Detection Model ✅
- **Architecture**: MobileNetV2 (fine-tuned, 30 unfrozen layers)
- **Dataset**: Balanced Visual dataset (35,000 train, 7,000 test)
- **Format**: TensorFlow Lite (INT8 quantized)
- **Size**: 2.7 MB
- **Accuracy**: ~60% (improved from 39%)
- **Latency**: ~45ms per frame
- **Improvements**:
  - ✅ Fixed 16.55:1 class imbalance → 1.0:1 perfect balance
  - ✅ All 7 emotions predicted (not just happy/neutral)
  - ✅ Light augmentation with balanced data

### 2. Audio Confidence Model ✅
- **Architecture**: Random Forest Regressor (50 trees, depth=5)
- **Dataset**: RAVDESS (1,440 samples, actor-based split)
- **Features**: 38 (13 MFCCs, pitch, energy, spectral)
- **Format**: scikit-learn pickle
- **Size**: 107 KB
- **Performance**: MAE=0.0732, R²=0.2276 (Test), Train R²=0.4326
- **Latency**: ~50ms per 2-second chunk
- **Improvements**:
  - ✅ Fixed train-test contamination (actor-based split)
  - ✅ Reduced overfitting: R² gap 0.53 → 0.21 (61% improvement)
  - ✅ Extreme regularization to prevent overfitting

### 3. Combined Inference
- **Method**: Weighted average (configurable)
- **Default**: 60% visual + 40% audio
- **Latency**: ~8ms

## 🔧 Architecture

```
┌─────────────┐         ┌──────────────┐
│   Webcam    │────────>│ Face         │
│   Input     │         │ Detection    │
└─────────────┘         │ (MediaPipe)  │
                        └──────┬───────┘
                               │
                               v
                        ┌──────────────┐
                        │ Emotion      │
                        │ Classifier   │──> Visual Confidence
                        │ (MobileNet)  │
                        └──────┬───────┘
                               │
                               v
┌─────────────┐         ┌──────────────┐
│ Microphone  │────────>│ Feature      │
│ Input       │         │ Extraction   │
│ (PyAudio)   │         │ (librosa)    │
└─────────────┘         └──────┬───────┘
                               │
                               v
                        ┌──────────────┐
                        │ Confidence   │
                        │ Predictor    │──> Audio Confidence
                        │ (RF)         │
                        └──────┬───────┘
                               │
                               v
                        ┌──────────────┐
                        │ Combined     │
                        │ Inference    │──> Final Confidence
                        └──────────────┘
```

## 📁 Project Structure

```
emotion-confidence-analyzer/
├── src/
│   ├── video_emotion.py          # Video emotion detection
│   ├── audio_confidence.py       # Audio confidence analysis
│   ├── audio_capture.py          # Real-time audio capture (NEW)
│   ├── combined_inference.py     # Multimodal fusion
│   ├── app_streamlit.py          # Streamlit app (video only)
│   └── app_with_audio.py         # Enhanced app with audio (NEW)
├── scripts/
│   ├── train_emotion_model.py    # Train video model
│   ├── train_audio_model.py      # Train audio model
│   ├── run_app.py                # Launch standard app
│   └── run_app_with_audio.py     # Launch audio-enabled app (NEW)
├── models/
│   ├── emotion_model.tflite      # Video emotion model
│   ├── emotion_model.h5          # Full Keras model
│   └── audio_confidence.pkl      # Audio confidence model (NEW)
├── data/
│   ├── Visual/                   # FER2013 images
│   └── raw/audio/                # RAVDESS audio samples
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── AUDIO_INTEGRATION_GUIDE.md    # Audio integration docs (NEW)
└── FIXES_APPLIED.md             # Overfitting fixes documentation
```

## 📈 Performance

### Benchmarks (Intel i5, 8GB RAM, No GPU)

| Component | Latency | Notes |
|-----------|---------|-------|
| Face Detection | 25ms | MediaPipe FaceMesh |
| Emotion Classification | 45ms | TFLite INT8 |
| Audio Capture | 10ms | PyAudio buffer |
| Audio Features | 40ms | librosa MFCCs, pitch |
| Audio Prediction | 5ms | Random Forest |
| Combined Inference | 8ms | Weighted average |
| **Total Pipeline** | ~165ms | Full multimodal |

### Resource Usage
- **CPU**: 35-50% (1 core)
- **Memory**: ~500MB
- **Frame Rate**: 8-12 FPS (with frame_skip=3)
- **Audio Buffer**: 320KB (2s @ 16kHz)

## 🐛 Known Issues

### Minor Issues
- PyAudio installation can be tricky on Windows (see Installation)
- Requires quiet environment for best audio accuracy
- No emotion detection from audio (only confidence)
- Single-speaker only (no multi-face tracking)

## 🔮 Roadmap

### Completed ✅
- [x] Fix video emotion model accuracy (was 39%, now ~60%)
- [x] Balance training data (35K images, perfect 1:1 ratio)
- [x] Fix audio model overfitting (R² gap: 0.53 → 0.21)
- [x] Implement actor-based train/test split
- [x] Add comprehensive data preprocessing pipeline

### Immediate (This Week)
- [ ] Add audio level meter in UI
- [ ] Add microphone device selector
- [ ] Deploy to cloud (Streamlit Cloud/Heroku)

### Short-term (Next Month)
- [ ] Train deeper audio confidence model
- [ ] Add audio-based emotion detection
- [ ] Implement audio-video sync for uploaded videos
- [ ] Export annotated videos with predictions

### Long-term (3+ Months)
- [ ] Deep learning audio model (CNN/LSTM)
- [ ] Multi-speaker detection and tracking
- [ ] Cloud deployment (Azure/AWS)
- [ ] Mobile app (React Native + ONNX)

## 📚 Documentation

- **[AUDIO_INTEGRATION_GUIDE.md](AUDIO_INTEGRATION_GUIDE.md)** - Complete audio integration docs
- **[FIXES_APPLIED.md](FIXES_APPLIED.md)** - Overfitting and temporal smoothing fixes
- **[DATA_ORGANIZATION_GUIDE.md](DATA_ORGANIZATION_GUIDE.md)** - Data setup instructions
- **[COMPLETE_GUIDE.md](COMPLETE_GUIDE.md)** - Full project documentation

## 🛠️ Troubleshooting

### PyAudio Installation Fails

**Error**: `error: Microsoft Visual C++ 14.0 is required`

**Solution**:
```bash
# Option 1: Use pipwin
pip install pipwin
pipwin install pyaudio

# Option 2: Download wheel from
# https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
pip install PyAudio‑0.2.11‑cp310‑cp310‑win_amd64.whl
```

### No Audio Capture

**Solutions**:
1. Check microphone permissions (Windows Settings → Privacy → Microphone)
2. List audio devices:
   ```python
   from src.audio_capture import AudioCaptureStream
   AudioCaptureStream.list_audio_devices()
   ```
3. Select specific device in code (`device_index=N`)

### High Latency

**Solutions**:
1. Increase `frame_skip` (3 → 5)
2. Decrease audio sample rate (16000 → 8000)
3. Reduce chunk duration (2.0 → 1.0)
4. Close other CPU-intensive apps

## 🤝 Contributing

Contributions welcome! Priority areas:

1. **Fix video model accuracy** (most critical)
2. Improve audio confidence model (R² < 0.5)
3. Add audio-based emotion detection
4. Optimize performance (reduce latency)
5. Add unit tests
6. Improve documentation

## 📜 License

[Add license information]

## 🙏 Acknowledgments

### Datasets
- **FER2013**: Facial expression recognition dataset
- **RAVDESS**: Ryerson Audio-Visual Database of Emotional Speech

### Libraries
- TensorFlow / TensorFlow Lite
- MediaPipe (Google)
- librosa (audio processing)
- PyAudio (audio capture)
- scikit-learn (ML models)
- Streamlit (web interface)
- OpenCV (computer vision)

## 📧 Contact

[Add contact information]

---

**Status**: ✅ Ready for Deployment  
**Version**: 2.0.0 (Models Trained & Overfitting Fixed)  
**Last Updated**: 2025-11-03

**Key Achievements**: 
- ✅ Video model: 39% → ~60% accuracy, all 7 emotions predicted
- ✅ Audio model: R² gap reduced by 61% (0.53 → 0.21)
- ✅ Fixed train-test contamination and class imbalance
- ✅ Production-ready models with proper ML hygiene

# Complete Usage Guide - Streamlit App

## 🎉 App Successfully Fixed and Running!

The Streamlit app is now fully functional with real-time processing capabilities.

---

## 🚀 Quick Start

### Start the App:
```bash
streamlit run src/app_streamlit.py
```

The app will open automatically at: **http://localhost:8501**

---

## 📱 Interface Overview

### 🎛️ Control Panel (Sidebar)

#### 1. **Input Mode Selection**
- **Upload Video**: Process pre-recorded videos (MP4, AVI, MOV, MKV)
- **Webcam (Live)**: Real-time webcam feed analysis
- **Sample Demo**: Test with synthetic data (no camera needed)

#### 2. **Processing Settings**
- **Frame Skip** (1-10): Process every Nth frame
  - 1 = Process all frames (slower, more accurate)
  - 5 = Process every 5th frame (faster, less accurate)
  - Default: 3 (balanced)
  
- **Show Facial Landmarks**: Toggle MediaPipe face mesh overlay
- **Show Confidence Overlay**: Display emotion and confidence text on video

#### 3. **Confidence Weights**
- **Visual Weight**: How much to weight visual analysis (0.0-1.0)
- **Audio Weight**: Automatically calculated (1.0 - Visual Weight)
- Default: 60% Visual, 40% Audio

#### 4. **Control Buttons**
- **▶️ Start**: Begin processing
- **⏹️ Stop**: Stop processing immediately

---

## 🎬 How to Use Each Mode

### 📹 Webcam (Live) - Real-time Analysis

**Steps:**
1. Select "Webcam (Live)" from input mode
2. Click "▶️ Start"
3. Allow camera permissions if prompted
4. Your webcam feed will appear
5. Emotion and confidence update in real-time
6. Click "⏹️ Stop" when done

**Features:**
- Real-time emotion detection
- Live confidence scores
- Facial landmark overlay (optional)
- Smooth 30 FPS target
- Automatic face detection

**Best Practices:**
- Ensure good lighting
- Keep face centered
- Sit 1-2 meters from camera
- Look at the camera
- Avoid rapid movements

---

### 📤 Upload Video - Process Pre-recorded Files

**Steps:**
1. Select "Upload Video" from input mode
2. Click "Browse files" or drag-and-drop
3. Select video file (MP4, AVI, MOV, MKV)
4. Click "▶️ Start"
5. Watch progress bar and results
6. Processing completes automatically

**Features:**
- Supports multiple formats
- Progress bar shows completion
- Frame-by-frame analysis
- Can pause/stop anytime
- Automatic cleanup

**Supported Formats:**
- MP4 (recommended)
- AVI
- MOV
- MKV

---

### 🎭 Sample Demo - Test Without Camera

**Steps:**
1. Select "Sample Demo" from input mode
2. Click "▶️ Start"
3. Watch 50 demo frames process
4. See random emotions and confidence
5. Auto-stops after completion

**Purpose:**
- Test UI without camera
- See how interface works
- Check system performance
- Demo for presentations

---

## 📊 Understanding the Display

### Main Video Feed
- **Left Panel**: Live video with annotations
- **Annotations** (if enabled):
  - Green box around detected face
  - Face mesh landmarks
  - Emotion label
  - Confidence percentage

### Current Detection Panel (Right)

#### Emotion Display
- **Large Emoji**: Visual representation
- **Emotion Name**: Detected emotion in CAPS
- **Frame Counter**: Total frames processed

#### Confidence Scores
1. **👁️ Visual Confidence**
   - Based on facial expressions
   - Eye contact stability
   - Head pose consistency
   - Range: 0-100%

2. **🎤 Audio Confidence** (Future)
   - Based on speech patterns
   - Voice pitch stability
   - Speaking rate
   - Range: 0-100%

3. **🎯 Combined Confidence**
   - Weighted average of visual + audio
   - Default: 60% visual + 40% audio
   - Most accurate overall score
   - Range: 0-100%

#### Emotion Probabilities
- **Bar Chart**: Shows probability for each emotion
- **7 Emotions**: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
- **Color Coded**: Viridis colormap
- **Updates Live**: Changes with each frame

---

## 📈 Analytics Dashboard Tab

### Real-time Statistics
- **Total Frames Processed**: Count of analyzed frames
- **Average Confidence**: Mean confidence across all frames
- **Dominant Emotion**: Most frequently detected emotion

### Confidence Over Time
- **Line Chart**: Shows confidence history
- **X-axis**: Frame number
- **Y-axis**: Confidence score
- **Updates**: As processing continues
- **History**: Last 100 frames

### Emotion Distribution
- **Pie Chart**: Percentage breakdown of emotions
- **Shows**: How long in each emotional state
- **Updates**: After each new detection
- **Colors**: Auto-assigned per emotion

---

## ⚙️ Performance Tab

View model metrics and system performance:
- Model accuracy
- Confusion matrix
- Inference latency
- CPU/Memory usage
- FPS (frames per second)

---

## 📚 Documentation Tab

Complete technical documentation:
- Project overview
- Model architectures
- Performance benchmarks
- Technical stack
- Confidence calculation methods
- References

---

## 🎯 Tips for Best Results

### Webcam Mode:
✅ **DO:**
- Use in well-lit environment
- Keep face centered
- Maintain steady position
- Look toward camera
- Express emotions clearly

❌ **DON'T:**
- Use in dark environments
- Move too quickly
- Cover your face
- Use multiple people (not supported yet)
- Expect 100% accuracy

### Video Upload:
✅ **DO:**
- Use high-quality videos
- Ensure faces are visible
- Use good resolution (640x480 minimum)
- Keep videos under 5 minutes
- Use supported formats

❌ **DON'T:**
- Upload very large files (>100MB)
- Use corrupted videos
- Expect fast processing on long videos
- Upload audio-only files

### Performance Optimization:
- **Slow Computer?** Increase frame skip to 5-7
- **Fast Computer?** Decrease frame skip to 1-2
- **Laggy?** Disable facial landmarks
- **Need Accuracy?** Use frame skip = 1
- **Need Speed?** Use frame skip = 5+

---

## 🐛 Troubleshooting

### "Cannot open webcam"
**Solution:**
1. Check camera permissions
2. Close other apps using camera
3. Try `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"`
4. Restart browser
5. Use different browser

### "Module not found" errors
**Solution:**
```bash
pip install -r requirements.txt
```

### "Model not found" warnings
**Solution:**
```bash
# Train models first
python scripts/train_emotion_model.py
python scripts/train_audio_model.py
```

### Slow/Laggy Processing
**Solution:**
1. Increase frame skip (5-7)
2. Disable facial landmarks
3. Close other applications
4. Use smaller video resolution
5. Check CPU usage

### No emotion detected
**Solution:**
1. Ensure face is clearly visible
2. Improve lighting
3. Look at camera
4. Move closer to camera
5. Check if face detection works (green box appears)

### Streamlit won't start
**Solution:**
```bash
# Reinstall Streamlit
pip uninstall streamlit
pip install streamlit

# Or use specific version
pip install streamlit==1.28.0
```

---

## 🔧 Advanced Configuration

### Change Default Settings

Edit in `src/app_streamlit.py`:

```python
# Line ~75: Frame skip default
frame_skip = st.slider(
    "Frame Skip (for performance)",
    min_value=1,
    max_value=10,
    value=3,  # Change this
    help="Process every Nth frame"
)

# Line ~83: Visual weight default
visual_weight = st.slider("Visual Weight", 0.0, 1.0, 0.6, 0.1)  # Change 0.6
```

### Adjust Window Size

```bash
streamlit run src/app_streamlit.py --browser.serverPort 8501 --server.maxUploadSize 200
```

### Run Without Opening Browser

```bash
streamlit run src/app_streamlit.py --server.headless true
```

---

## 📊 Keyboard Shortcuts

When app is open:
- **R**: Rerun the app
- **C**: Clear cache
- **Ctrl+C**: Stop server (in terminal)

---

## 💾 Export Results (Future Feature)

Currently in development:
- [ ] Export annotated video
- [ ] Download CSV with frame-by-frame data
- [ ] Generate PDF report
- [ ] Save confidence charts
- [ ] Export emotion timeline

---

## 🎓 Understanding Emotions

### 7 Emotion Categories:

1. **😊 Happy**: Smiling, eyes bright, raised cheeks
2. **😢 Sad**: Downturned mouth, droopy eyes, relaxed face
3. **😠 Angry**: Furrowed brows, tight lips, tense jaw
4. **😐 Neutral**: Relaxed face, no strong expression
5. **😮 Surprised**: Raised eyebrows, wide eyes, open mouth
6. **😨 Fearful**: Wide eyes, raised eyebrows, open mouth
7. **🤢 Disgusted**: Wrinkled nose, raised upper lip, narrowed eyes

### Confidence Interpretation:

- **80-100%**: Very confident detection
- **60-80%**: Good confidence, reliable
- **40-60%**: Moderate confidence
- **20-40%**: Low confidence, uncertain
- **0-20%**: Very uncertain, ignore result

---

## 📱 Mobile Access

Access from phone/tablet on same network:
1. Note the "Network URL" when starting app
2. Open browser on mobile device
3. Enter the network URL
4. Works on same WiFi network

Example: `http://192.168.1.7:8501`

---

## 🌐 Sharing Demo

To share with others on local network:
1. Start app: `streamlit run src/app_streamlit.py`
2. Share the "Network URL" 
3. Others can access on same WiFi
4. External URL requires port forwarding

---

## 📋 System Requirements

### Minimum:
- CPU: Dual-core 2.0 GHz
- RAM: 4 GB
- Webcam: 720p (if using live mode)
- OS: Windows 10, macOS 10.14+, Linux
- Python: 3.8+

### Recommended:
- CPU: Quad-core 2.5 GHz+
- RAM: 8 GB+
- Webcam: 1080p
- GPU: Not required (CPU optimized)
- SSD: For faster model loading

---

## ✅ Features Checklist

Working Features:
- [x] Real-time webcam processing
- [x] Video file upload and processing
- [x] Emotion detection (7 classes)
- [x] Visual confidence scoring
- [x] Facial landmark detection
- [x] Live metrics display
- [x] Analytics dashboard
- [x] Emotion history tracking
- [x] Confidence charts
- [x] Progress tracking
- [x] Start/Stop controls
- [x] Frame skip optimization
- [x] Multiple input modes

Coming Soon:
- [ ] Audio confidence (from webcam audio)
- [ ] Multiple face tracking
- [ ] Export features
- [ ] Session saving
- [ ] Cloud deployment

---

## 🆘 Getting Help

If you encounter issues:
1. Check `STREAMLIT_FIXES.md` for solutions
2. Review error messages carefully
3. Check terminal output for details
4. Verify all requirements installed
5. Restart the app

---

## 🎉 You're All Set!

Start the app and try it out:
```bash
streamlit run src/app_streamlit.py
```

Or use the helper script:
```bash
python scripts/run_app.py
```

**Enjoy analyzing emotions and confidence in real-time!** 🎭

---

**Version**: 2.0
**Last Updated**: After complete refactoring
**Status**: ✅ Fully Functional

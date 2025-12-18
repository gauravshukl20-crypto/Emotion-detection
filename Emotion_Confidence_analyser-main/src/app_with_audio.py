"""
Enhanced Streamlit app with real-time audio capture integrated.
Combines webcam video emotion detection with microphone audio confidence analysis.
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import tempfile
import time
from PIL import Image
import io
import sys
import threading
import queue

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import custom modules
try:
    from video_emotion import VideoEmotionDetector
    from audio_confidence import AudioConfidenceDetector
    from audio_capture import AudioCaptureStream, RealTimeAudioProcessor
    try:
        from combined_inference import CombinedAnalyzer
    except ImportError:
        CombinedAnalyzer = None
    VIDEO_AVAILABLE = True
except ImportError as e:
    st.error(f"⚠️ Error importing modules: {e}")
    VIDEO_AVAILABLE = False
    VideoEmotionDetector = None
    AudioConfidenceDetector = None
    CombinedAnalyzer = None
    AudioCaptureStream = None
    RealTimeAudioProcessor = None

# Page configuration
st.set_page_config(
    page_title="Emotion & Confidence Analyzer",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processing' not in st.session_state:
    st.session_state.processing = False
if 'results_history' not in st.session_state:
    st.session_state.results_history = []
if 'current_emotion' not in st.session_state:
    st.session_state.current_emotion = "neutral"
if 'confidence_scores' not in st.session_state:
    st.session_state.confidence_scores = {'visual': 0.0, 'audio': 0.0, 'combined': 0.0}
if 'emotion_probs' not in st.session_state:
    st.session_state.emotion_probs = np.zeros(7)
if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []
if 'confidence_history' not in st.session_state:
    st.session_state.confidence_history = {'visual': [], 'audio': [], 'combined': []}
if 'webcam_active' not in st.session_state:
    st.session_state.webcam_active = False
if 'audio_capture' not in st.session_state:
    st.session_state.audio_capture = None
if 'audio_processor' not in st.session_state:
    st.session_state.audio_processor = None
if 'audio_active' not in st.session_state:
    st.session_state.audio_active = False

# Initialize models
@st.cache_resource
def load_models():
    """Load emotion and confidence models."""
    models = {
        'video': None,
        'audio': None,
        'combined': None
    }
    
    if VIDEO_AVAILABLE and VideoEmotionDetector:
        try:
            model_path = Path("models/emotion_model.tflite")
            if model_path.exists():
                models['video'] = VideoEmotionDetector(model_path=str(model_path))
                st.success("✓ Video emotion model loaded")
            else:
                models['video'] = VideoEmotionDetector()  # Use without model
                st.warning("⚠️ Video model not found, using demo mode")
        except Exception as e:
            st.error(f"Error loading video model: {e}")
    
    if VIDEO_AVAILABLE and AudioConfidenceDetector:
        try:
            audio_model_path = Path("models/audio_confidence.pkl")
            if audio_model_path.exists():
                models['audio'] = AudioConfidenceDetector(model_path=str(audio_model_path))
                st.success("✓ Audio confidence model loaded")
            else:
                models['audio'] = AudioConfidenceDetector()
                st.warning("⚠️ Audio model not found, using demo mode")
        except Exception as e:
            st.error(f"Error loading audio model: {e}")
    
    if CombinedAnalyzer and models['video'] and models['audio']:
        try:
            models['combined'] = CombinedAnalyzer(models['video'], models['audio'])
            st.success("✓ Combined analyzer initialized")
        except Exception as e:
            st.error(f"Error initializing combined analyzer: {e}")
    
    return models

# Header
st.markdown('<p class="main-header">🎭 AI Emotion & Confidence Analyzer (with Live Audio)</p>', unsafe_allow_html=True)

# Load models
models = load_models()

def start_audio_capture(sample_rate=16000, chunk_duration=2.0):
    """Start real-time audio capture from microphone."""
    try:
        if st.session_state.audio_capture is None:
            # Create audio capture stream
            st.session_state.audio_capture = AudioCaptureStream(
                sample_rate=sample_rate,
                chunk_duration=chunk_duration,
                channels=1
            )
            st.session_state.audio_capture.start()
            
            # Create audio processor
            if models['audio']:
                st.session_state.audio_processor = RealTimeAudioProcessor(
                    models['audio'],
                    sample_rate=sample_rate,
                    chunk_duration=chunk_duration
                )
            
            st.session_state.audio_active = True
            return True
    except Exception as e:
        st.error(f"❌ Failed to start audio capture: {e}")
        st.info("💡 Tip: On Windows, you may need to install PyAudio from a wheel file")
        return False

def stop_audio_capture():
    """Stop audio capture and cleanup."""
    if st.session_state.audio_capture:
        try:
            st.session_state.audio_capture.stop()
            st.session_state.audio_capture = None
            st.session_state.audio_processor = None
            st.session_state.audio_active = False
        except Exception as e:
            st.error(f"Error stopping audio: {e}")

def process_audio_async():
    """Process audio in background and update session state."""
    if not st.session_state.audio_active or not st.session_state.audio_capture:
        return
    
    try:
        # Get latest audio chunk
        audio_chunk = st.session_state.audio_capture.get_audio_chunk()
        
        if audio_chunk is not None and st.session_state.audio_processor:
            # Process audio and get confidence
            result = st.session_state.audio_processor.process_audio_chunk(audio_chunk)
            
            if result.get('success', False):
                # Update audio confidence
                st.session_state.confidence_scores['audio'] = result.get('smoothed_confidence', 0.0)
                
                # Add to history
                st.session_state.confidence_history['audio'].append(
                    st.session_state.confidence_scores['audio']
                )
                
                # Keep only last 100 entries
                if len(st.session_state.confidence_history['audio']) > 100:
                    st.session_state.confidence_history['audio'].pop(0)
    
    except Exception as e:
        pass  # Silently fail to avoid cluttering UI

def process_frame(frame, detector, frame_skip_count):
    """Process a single frame and return results."""
    if detector is None:
        return None
    
    try:
        result = detector.process_frame(frame, draw_landmarks=show_landmarks)
        return result
    except Exception as e:
        st.error(f"Error processing frame: {e}")
        return None

def update_session_state(result, visual_weight=0.6):
    """Update session state with new results."""
    if result and result.get('success', False):
        st.session_state.current_emotion = result.get('emotion', 'neutral')
        st.session_state.confidence_scores['visual'] = result.get('visual_confidence', 0.0)
        st.session_state.emotion_probs = result.get('emotion_probs', np.zeros(7))
        st.session_state.frame_count += 1
        
        # Update history
        st.session_state.emotion_history.append(st.session_state.current_emotion)
        st.session_state.confidence_history['visual'].append(st.session_state.confidence_scores['visual'])
        
        # Calculate combined confidence
        visual_conf = st.session_state.confidence_scores['visual']
        audio_conf = st.session_state.confidence_scores['audio']
        combined_conf = (visual_conf * visual_weight) + (audio_conf * (1 - visual_weight))
        st.session_state.confidence_scores['combined'] = combined_conf
        st.session_state.confidence_history['combined'].append(combined_conf)
        
        # Keep only last 100 entries
        if len(st.session_state.emotion_history) > 100:
            st.session_state.emotion_history.pop(0)
            st.session_state.confidence_history['visual'].pop(0)
            st.session_state.confidence_history['combined'].pop(0)

def process_webcam(video_placeholder, status_text, visual_weight):
    """Process webcam feed with integrated audio."""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Cannot open webcam. Please check your camera connection.")
        st.session_state.processing = False
        st.session_state.webcam_active = False
        return
    
    status_text.success("✓ Webcam active" + (" + Audio capturing" if st.session_state.audio_active else ""))
    frame_count = 0
    last_audio_update = time.time()
    
    while st.session_state.processing and st.session_state.webcam_active:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Failed to grab frame from webcam")
            break
        
        frame_count += 1
        
        # Process audio every 0.5 seconds
        if time.time() - last_audio_update > 0.5:
            process_audio_async()
            last_audio_update = time.time()
        
        # Skip frames for performance
        if frame_count % frame_skip != 0:
            continue
        
        # Process frame
        result = process_frame(frame, models['video'], frame_count)
        
        if result:
            update_session_state(result, visual_weight)
            annotated_frame = result.get('annotated_frame', frame)
            
            # Add overlays
            if show_confidence:
                cv2.putText(annotated_frame, 
                           f"Emotion: {st.session_state.current_emotion.upper()}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, 
                           f"Visual: {st.session_state.confidence_scores['visual']:.2%}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(annotated_frame, 
                           f"Audio: {st.session_state.confidence_scores['audio']:.2%}", 
                           (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)
                cv2.putText(annotated_frame, 
                           f"Combined: {st.session_state.confidence_scores['combined']:.2%}", 
                           (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            
            # Display
            video_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)
        else:
            video_placeholder.image(frame, channels="BGR", use_container_width=True)
        
        time.sleep(0.01)  # Small delay
    
    cap.release()
    st.session_state.processing = False
    st.session_state.webcam_active = False
    status_text.text("Webcam stopped")

# Sidebar
with st.sidebar:
    st.header("⚙️ Control Panel")
    
    input_mode = st.radio(
        "Select Input Mode",
        ["Webcam + Microphone (Live)", "Upload Video", "Sample Demo"],
        help="Choose your input source"
    )
    
    st.divider()
    
    # Audio settings
    if input_mode == "Webcam + Microphone (Live)":
        st.subheader("🎤 Audio Capture")
        enable_audio = st.checkbox("Enable Microphone", value=True)
        
        if enable_audio:
            audio_sample_rate = st.selectbox(
                "Sample Rate",
                options=[8000, 16000, 22050, 44100],
                index=1,  # 16000 Hz default
                help="Higher rates = better quality but more processing"
            )
            audio_chunk_duration = st.slider(
                "Audio Chunk (seconds)",
                min_value=0.5,
                max_value=3.0,
                value=2.0,
                step=0.5,
                help="Duration of each audio segment for analysis"
            )
        else:
            audio_sample_rate = 16000
            audio_chunk_duration = 2.0
    
    if input_mode == "Upload Video":
        uploaded_file = st.file_uploader(
            "Upload Video File",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Supported formats: MP4, AVI, MOV, MKV"
        )
    
    st.divider()
    
    # Processing settings
    st.subheader("Processing Settings")
    frame_skip = st.slider(
        "Frame Skip (for performance)",
        min_value=1,
        max_value=10,
        value=3,
        help="Process every Nth frame"
    )
    
    show_landmarks = st.checkbox("Show Facial Landmarks", value=True)
    show_confidence = st.checkbox("Show Confidence Overlay", value=True)
    
    st.divider()
    
    # Weights for combined confidence
    st.subheader("Confidence Weights")
    visual_weight = st.slider("Visual Weight", 0.0, 1.0, 0.6, 0.1)
    audio_weight = 1.0 - visual_weight
    st.caption(f"Audio Weight: {audio_weight:.1f}")
    
    st.divider()
    
    # Control buttons
    col1, col2 = st.columns(2)
    with col1:
        start_btn = st.button("▶️ Start", use_container_width=True, type="primary")
    with col2:
        stop_btn = st.button("⏹️ Stop", use_container_width=True)
    
    if stop_btn:
        st.session_state.processing = False
        st.session_state.webcam_active = False
        stop_audio_capture()
    
    if start_btn:
        if input_mode == "Webcam + Microphone (Live)":
            st.session_state.processing = True
            st.session_state.webcam_active = True
            
            # Start audio capture if enabled
            if enable_audio and AudioCaptureStream:
                with st.spinner("Starting microphone..."):
                    audio_started = start_audio_capture(audio_sample_rate, audio_chunk_duration)
                    if audio_started:
                        st.success("✓ Microphone active!")
            else:
                st.warning("⚠️ Audio capture disabled or not available")
                
        elif input_mode == "Upload Video" and 'uploaded_file' in locals() and uploaded_file:
            st.session_state.processing = True
        elif input_mode == "Sample Demo":
            st.session_state.processing = True
    
    st.divider()
    
    # Audio status
    if st.session_state.audio_active:
        st.success("🎤 Microphone: ACTIVE")
        if st.session_state.audio_processor:
            predictions = st.session_state.audio_processor.predictions_made
            avg_conf = st.session_state.audio_processor.avg_confidence
            st.caption(f"Predictions: {predictions}, Avg: {avg_conf:.2%}")
    else:
        st.info("🎤 Microphone: INACTIVE")

# Main content area with tabs
tab1, tab2, tab3 = st.tabs(["📹 Live Analysis", "📊 Analytics", "📚 Documentation"])

with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Video Feed")
        video_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # Handle different input modes
        if st.session_state.processing:
            if input_mode == "Webcam + Microphone (Live)":
                # Process webcam with audio
                process_webcam(video_placeholder, status_placeholder, visual_weight)
                
            elif input_mode == "Sample Demo":
                # Demo mode
                status_placeholder.info("📺 Demo Mode")
                for i in range(50):
                    if not st.session_state.processing:
                        break
                    
                    demo_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                    cv2.putText(demo_frame, f"Demo Frame {i+1}/50", (200, 240),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    
                    st.session_state.current_emotion = np.random.choice(['happy', 'neutral', 'sad'])
                    st.session_state.confidence_scores['visual'] = np.random.uniform(0.6, 0.95)
                    st.session_state.confidence_scores['audio'] = np.random.uniform(0.5, 0.9)
                    st.session_state.confidence_scores['combined'] = (
                        st.session_state.confidence_scores['visual'] * visual_weight +
                        st.session_state.confidence_scores['audio'] * (1 - visual_weight)
                    )
                    
                    video_placeholder.image(demo_frame, channels="BGR", use_container_width=True)
                    time.sleep(0.1)
                
                st.session_state.processing = False
                status_placeholder.success("✓ Demo complete!")
        else:
            # Waiting state
            demo_image = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(demo_image, "Click START to begin", (150, 220),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(demo_image, f"Mode: {input_mode}", (180, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            video_placeholder.image(demo_image, channels="BGR", use_container_width=True)
            status_placeholder.info(f"Ready - {input_mode}")
    
    with col2:
        st.subheader("Current Detection")
        
        # Emotion display
        emotion_emojis = {
            'happy': '😊', 'sad': '😢', 'angry': '😠', 'neutral': '😐',
            'surprised': '😮', 'fearful': '😨', 'disgusted': '🤢',
            'disgust': '🤢', 'fear': '😨', 'surprise': '😮'
        }
        
        current_emoji = emotion_emojis.get(st.session_state.current_emotion.lower(), '😊')
        
        st.markdown(f"""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
        border-radius: 15px; margin-bottom: 1rem;'>
            <h1 style='color: white; margin: 0; font-size: 4rem;'>{current_emoji}</h1>
            <h2 style='color: white; margin: 0.5rem 0;'>{st.session_state.current_emotion.upper()}</h2>
            <p style='color: rgba(255,255,255,0.8); margin: 0;'>Frame: {st.session_state.frame_count}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence metrics
        st.subheader("Confidence Scores")
        
        visual_conf = st.session_state.confidence_scores.get('visual', 0.0)
        audio_conf = st.session_state.confidence_scores.get('audio', 0.0)
        combined_conf = st.session_state.confidence_scores.get('combined', 0.0)
        
        # Visual confidence
        col_v1, col_v2 = st.columns([3, 1])
        with col_v1:
            st.metric("👁️ Visual", f"{visual_conf:.2%}")
        with col_v2:
            st.progress(float(visual_conf))
        
        # Audio confidence
        col_a1, col_a2 = st.columns([3, 1])
        with col_a1:
            audio_status = "🎤 Audio" if st.session_state.audio_active else "🎤 Audio (OFF)"
            st.metric(audio_status, f"{audio_conf:.2%}")
        with col_a2:
            st.progress(float(audio_conf))
        
        # Combined confidence
        col_c1, col_c2 = st.columns([3, 1])
        with col_c1:
            st.metric("🎯 Combined", f"{combined_conf:.2%}")
        with col_c2:
            st.progress(float(combined_conf))
        
        # Emotion probabilities
        st.subheader("Emotion Probabilities")
        emotions_list = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        probabilities = st.session_state.emotion_probs
        
        if len(probabilities) != 7:
            probabilities = np.random.dirichlet(np.ones(7) * 10)
        
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = plt.cm.viridis(np.linspace(0, 1, len(emotions_list)))
        bars = ax.barh(emotions_list, probabilities, color=colors)
        ax.set_xlabel('Probability', fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_title('Emotion Distribution', fontsize=12, fontweight='bold')
        
        for i, (bar, prob) in enumerate(zip(bars, probabilities)):
            if prob > 0.05:
                ax.text(prob, i, f'{prob:.2f}', va='center', ha='left', fontsize=8)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with tab2:
    st.header("📊 Analysis Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    total_frames = st.session_state.frame_count
    avg_confidence = np.mean(st.session_state.confidence_history['combined']) if st.session_state.confidence_history['combined'] else 0.0
    
    if st.session_state.emotion_history:
        from collections import Counter
        emotion_counts = Counter(st.session_state.emotion_history)
        dominant_emotion = emotion_counts.most_common(1)[0][0] if emotion_counts else "Neutral"
    else:
        dominant_emotion = "Neutral"
    
    with col1:
        st.metric("Total Frames", f"{total_frames}")
    with col2:
        st.metric("Avg Combined Confidence", f"{avg_confidence:.2%}")
    with col3:
        st.metric("Dominant Emotion", dominant_emotion.capitalize())
    
    st.divider()
    
    # Time series charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confidence Over Time")
        if len(st.session_state.confidence_history['combined']) > 0:
            history_df = pd.DataFrame({
                'Frame': range(len(st.session_state.confidence_history['combined'])),
                'Visual': st.session_state.confidence_history['visual'] + 
                         [0] * (len(st.session_state.confidence_history['combined']) - len(st.session_state.confidence_history['visual'])),
                'Audio': st.session_state.confidence_history['audio'] +
                         [0] * (len(st.session_state.confidence_history['combined']) - len(st.session_state.confidence_history['audio'])),
                'Combined': st.session_state.confidence_history['combined']
            })
            st.line_chart(history_df.set_index('Frame'))
        else:
            st.info("No data yet. Start processing to see confidence over time.")
    
    with col2:
        st.subheader("Emotion Distribution")
        if st.session_state.emotion_history:
            from collections import Counter
            emotion_counts = Counter(st.session_state.emotion_history)
            emotion_df = pd.DataFrame({
                'Emotion': list(emotion_counts.keys()),
                'Count': list(emotion_counts.values())
            })
            
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = plt.cm.Set3(np.linspace(0, 1, len(emotion_df)))
            ax.pie(emotion_df['Count'], labels=emotion_df['Emotion'],
                   autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('Emotion Distribution')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No data yet.")

with tab3:
    st.header("📚 Documentation")
    
    st.markdown("""
    ## 🎯 Real-Time Audio Integration
    
    This enhanced version integrates **real-time microphone capture** with video emotion detection
    for comprehensive multimodal analysis.
    
    ### 🎤 Audio Capture Features
    
    - **Live Microphone Input**: Captures audio directly from your default microphone
    - **Configurable Sample Rate**: Choose from 8kHz to 44.1kHz based on quality needs
    - **Adjustable Chunk Duration**: Process audio in 0.5-3 second segments
    - **Background Processing**: Audio capture runs in parallel with video analysis
    - **Feature Extraction**: Real-time MFCC, RMS, ZCR, and pitch analysis
    - **Confidence Prediction**: ML-based confidence scoring from speech patterns
    
    ### 🔧 How It Works
    
    1. **Audio Capture**: PyAudio streams microphone input continuously
    2. **Buffering**: Audio is buffered in fixed-duration chunks (default 2 seconds)
    3. **Feature Extraction**: librosa extracts acoustic features (MFCCs, energy, pitch)
    4. **Prediction**: Random Forest model predicts confidence from features
    5. **Smoothing**: Temporal smoothing over last 5 predictions for stability
    6. **Integration**: Combined with visual confidence using weighted average
    
    ### 📊 Audio Confidence Model
    
    - **Training Data**: 1,320 RAVDESS audio samples
    - **Features**: 40+ acoustic features
    - **Model**: Random Forest Regressor (200 trees)
    - **Performance**: MAE=0.057, R²=0.46 on test set
    - **Processing Time**: ~50ms per 2-second chunk
    
    ### ⚙️ Usage Tips
    
    1. **Grant Permissions**: Allow microphone access when prompted
    2. **Quiet Environment**: Background noise reduces accuracy
    3. **Speak Clearly**: Natural speech works best
    4. **Adjust Weights**: Tune visual/audio balance based on your setup
    5. **Monitor Audio Level**: Check that audio is being captured (indicator in sidebar)
    
    ### 🐛 Troubleshooting
    
    **No Audio Capture**:
    - Check microphone permissions in system settings
    - Try different audio device (update `device_index`)
    - Verify PyAudio installed: `pip install pyaudio`
    
    **Low Audio Quality**:
    - Increase sample rate (16kHz → 44.1kHz)
    - Reduce background noise
    - Use external microphone instead of built-in
    
    **High Latency**:
    - Decrease chunk duration (2.0s → 1.0s)
    - Reduce audio sample rate
    - Increase frame skip value
    
    ### 📦 Technical Stack
    
    - **Audio Capture**: PyAudio
    - **Audio Processing**: librosa, numpy
    - **Feature Extraction**: MFCCs, spectral features
    - **ML Model**: scikit-learn Random Forest
    - **Threading**: Background audio processing
    - **Integration**: Streamlit session state
    """)

# Cleanup on app close
def cleanup():
    """Cleanup resources when app closes."""
    stop_audio_capture()

# Register cleanup (Note: Streamlit doesn't have direct cleanup hooks)
# Users should click STOP button before closing

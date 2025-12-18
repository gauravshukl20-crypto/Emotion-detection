"""
Evaluate Combined System
End-to-end evaluation of the complete multi-modal pipeline
"""
import sys
from pathlib import Path

# Add src directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'tests'))
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import pandas as pd
import cv2
import time
from pathlib import Path

# Now these imports will work
from video_emotion import VideoEmotionDetector
from audio_confidence import AudioConfidenceDetector
from combined_inference import CombinedInference
from utils.visualization import plot_multi_panel_dashboard

def run_evaluation(video_path: str = None, audio_path: str = None):
    """Run end-to-end evaluation using test data."""
    
    # Initialize detectors
    video_detector = VideoEmotionDetector()
    audio_detector = AudioConfidenceDetector()
    
    # Initialize combined system with custom weights
    combined = CombinedInference(
        video_detector=video_detector,
        audio_detector=audio_detector,
        visual_weight=0.7,  # 70% visual
        audio_weight=0.3    # 30% audio
    )
    
    if video_path is None:
        # Use test video if no path provided
        video_path = str(Path(project_root) / "data/video_samples/test.mp4")
    if audio_path is None:
        # Use test audio if no path provided
        audio_path = str(Path(project_root) / "data/audio_samples/test.wav")
    
    # Load test data
    cap = cv2.VideoCapture(video_path)
    ret, video_frame = cap.read()
    if not ret:
        raise ValueError(f"Could not read video from {video_path}")
    
    # Load audio data (simplified for example)
    audio_data = np.zeros(22050)  # 1 second of silence at 22050Hz
    if Path(audio_path).exists():
        try:
            import librosa
            audio_data, _ = librosa.load(audio_path, duration=1.0)
        except Exception as e:
            print(f"Warning: Could not load audio, using silence: {e}")
    
    # Process frame with audio
    result = combined.process_frame_with_audio(
        frame=video_frame,
        audio_chunk=audio_data,
        draw_overlays=True
    )
    
    # Clean up
    cap.release()
    
    print("\nEvaluation Results:")
    print("-" * 20)
    print(f"Emotion: {result['emotion']}")
    print(f"Visual Confidence: {result['visual_confidence']:.2%}")
    print(f"Audio Confidence: {result['audio_confidence']:.2%}")
    print(f"Combined Confidence: {result['combined_confidence']:.2%}")
    
    return result

if __name__ == "__main__":
    try:
        result = run_evaluation()
    except Exception as e:
        print(f"Evaluation failed: {e}")
        raise
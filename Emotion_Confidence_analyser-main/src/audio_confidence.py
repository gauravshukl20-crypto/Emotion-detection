"""
Audio Confidence Detection Module
Extracts audio features and estimates confidence from speech patterns
"""
# At the top of audio_confidence.py
import numpy as np
import librosa
import pickle
import time
import subprocess
import os
from pathlib import Path
from typing import Tuple, Dict, Optional
from scipy.stats import skew, kurtosis

# Multiple fallback options for video-to-audio extraction
# Priority: 1) FFmpeg (fastest), 2) OpenCV, 3) MoviePy (slowest)

# Try FFmpeg first (best option - fast and reliable)
FFMPEG_AVAILABLE = False
try:
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        FFMPEG_AVAILABLE = True
        print("✓ FFmpeg detected - will use for video-to-audio extraction")
except:
    pass

# Try OpenCV (good fallback)
OPENCV_AVAILABLE = False
try:
    import cv2
    OPENCV_AVAILABLE = True
    print("✓ OpenCV detected - available as fallback for video processing")
except ImportError:
    pass

# Try MoviePy (last resort - slower but works)
MOVIEPY_AVAILABLE = False
VideoFileClip = None  # Store reference
try:
    # MoviePy 2.x uses different import structure
    try:
        from moviepy import VideoFileClip as _VideoFileClip
        VideoFileClip = _VideoFileClip
    except ImportError:
        # Fallback for MoviePy 1.x
        from moviepy.editor import VideoFileClip as _VideoFileClip
        VideoFileClip = _VideoFileClip
    MOVIEPY_AVAILABLE = True
    print("✓ MoviePy detected - available as fallback")
except ImportError:
    pass

if not (FFMPEG_AVAILABLE or OPENCV_AVAILABLE or MOVIEPY_AVAILABLE):
    print("⚠️ No video-to-audio extraction tools available")
    print("   Install one of: ffmpeg, opencv-python, or moviepy")


class AudioConfidenceDetector:
    """
    Analyzes audio features to estimate speaker confidence level.
    Uses MFCCs, pitch, energy, and spectral features.
    """
    
    def __init__(self, model_path: str = None, sr: int = 22050):
        """
        Initialize audio confidence detector.
        
        Args:
            model_path: Path to trained audio confidence model (.pkl)
            sr: Sample rate for audio processing
        """
        self.sr = sr
        self.model_path = model_path
        self.model = None
        self.feature_names = []
        
        # Feature configuration
        self.n_mfcc = 13
        self.hop_length = 512
        self.n_fft = 2048
        
        # Feature history for temporal analysis
        self.feature_history = []
        self.history_length = 10  # Number of audio chunks to keep
        
        # Load model if provided
        if model_path:
            self._load_model(model_path)
    
    def _load_model(self, model_path: str):
        """Load pre-trained audio confidence model."""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Handle different pickle formats
            if isinstance(model_data, dict):
                # New format: {"model": ..., "feature_names": ..., "performance": ...}
                self.model = model_data.get("model")
                self.feature_names = model_data.get("feature_names", [])
                performance = model_data.get("performance", {})
                print(f"✓ Loaded audio confidence model from {model_path}")
                if performance:
                    print(f"  Model performance: MAE={performance.get('test_mae', 0):.4f}, R²={performance.get('test_r2', 0):.4f}")
            else:
                # Old format: just the model object
                self.model = model_data
                self.feature_names = []
                print(f"✓ Loaded audio confidence model from {model_path}")
        except Exception as e:
            print(f"✗ Failed to load audio model: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
            self.feature_names = []
    
    
    def extract_audio_from_video(self, video_path: str, output_path: str = None) -> Optional[str]:
        """
        Extract audio from video using multiple fallback methods.
        Priority: FFmpeg > OpenCV > MoviePy
        
        Args:
            video_path: Path to video file
            output_path: Optional output path for audio file
            
        Returns:
            Path to extracted audio file or None if failed
        """
        if output_path is None:
            output_path = str(Path(video_path).with_suffix('')) + '_audio.wav'
        
        # Method 1: FFmpeg (fastest and most reliable)
        if FFMPEG_AVAILABLE:
            try:
                print(f"🎬 Extracting audio with FFmpeg...")
                result = subprocess.run([
                    'ffmpeg', '-i', video_path,
                    '-vn',  # No video
                    '-acodec', 'pcm_s16le',  # PCM 16-bit
                    '-ar', str(self.sr),  # Sample rate
                    '-ac', '1',  # Mono
                    '-y',  # Overwrite
                    output_path
                ], capture_output=True, text=True, timeout=60)
                
                if result.returncode == 0 and os.path.exists(output_path):
                    print(f"✓ Extracted audio with FFmpeg: {output_path}")
                    return output_path
                else:
                    print(f"⚠️ FFmpeg failed: {result.stderr[:200]}")
            except Exception as e:
                print(f"⚠️ FFmpeg error: {e}")
        
        # Method 2: OpenCV + scipy.io.wavfile (good fallback)
        if OPENCV_AVAILABLE:
            try:
                print(f"🎬 Extracting audio with OpenCV + librosa...")
                import cv2
                
                # OpenCV can't extract audio directly, but we can use it with subprocess
                # This is a hybrid approach
                temp_audio = str(Path(output_path).with_suffix('.temp.wav'))
                
                # Use ffmpeg via subprocess if available
                if os.system(f'ffmpeg -version > nul 2>&1') == 0:
                    os.system(f'ffmpeg -i "{video_path}" -vn -acodec pcm_s16le -ar {self.sr} -ac 1 -y "{temp_audio}" > nul 2>&1')
                    if os.path.exists(temp_audio):
                        os.rename(temp_audio, output_path)
                        print(f"✓ Extracted audio with OpenCV+FFmpeg: {output_path}")
                        return output_path
            except Exception as e:
                print(f"⚠️ OpenCV extraction error: {e}")
        
        # Method 3: MoviePy (slowest but most compatible)
        if MOVIEPY_AVAILABLE and VideoFileClip is not None:
            try:
                print(f"🎬 Extracting audio with MoviePy...")
                
                with VideoFileClip(video_path) as clip:
                    if clip.audio is None:
                        print("✗ No audio track found in video.")
                        return None
                    clip.audio.write_audiofile(output_path, logger=None, fps=self.sr)
                
                if os.path.exists(output_path):
                    print(f"✓ Extracted audio with MoviePy: {output_path}")
                    return output_path
            except Exception as e:
                print(f"⚠️ MoviePy error: {e}")
        
        # All methods failed
        print("✗ All audio extraction methods failed!")
        print("   Please install one of:")
        print("   1. FFmpeg (recommended): https://ffmpeg.org/download.html")
        print("   2. pip install opencv-python")
        print("   3. pip install moviepy")
        return None

    
    def load_audio(self, audio_path: str, duration: float = None) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            audio_path: Path to audio file
            duration: Optional duration to load (seconds)
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, duration=duration)
            return y, sr
        except Exception as e:
            print(f"Error loading audio: {e}")
            return None, None
    
    def extract_mfcc_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features from audio.
        
        Args:
            audio: Audio signal
            
        Returns:
            MFCC features (n_mfcc x time_frames)
        """
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sr,
            n_mfcc=self.n_mfcc,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )
        return mfccs
    
    def extract_pitch_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract pitch-related features.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of pitch features
        """
        # Extract pitch using piptrack
        pitches, magnitudes = librosa.piptrack(
            y=audio,
            sr=self.sr,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )
        
        # Get pitch values (select highest magnitude pitch per frame)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:  # Valid pitch
                pitch_values.append(pitch)
        
        if len(pitch_values) == 0:
            return {
                'pitch_mean': 0.0,
                'pitch_std': 0.0,
                'pitch_range': 0.0,
                'pitch_variance': 0.0
            }
        
        pitch_values = np.array(pitch_values)
        
        return {
            'pitch_mean': float(np.mean(pitch_values)),
            'pitch_std': float(np.std(pitch_values)),
            'pitch_range': float(np.ptp(pitch_values)),
            'pitch_variance': float(np.var(pitch_values))
        }
    
    def extract_energy_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract energy-related features (RMS, ZCR).
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of energy features
        """
        # RMS Energy
        rms = librosa.feature.rms(y=audio, hop_length=self.hop_length)[0]
        
        # Zero-crossing rate
        zcr = librosa.feature.zero_crossing_rate(
            y=audio,
            hop_length=self.hop_length
        )[0]
        
        return {
            'rms_mean': float(np.mean(rms)),
            'rms_std': float(np.std(rms)),
            'rms_variance': float(np.var(rms)),
            'zcr_mean': float(np.mean(zcr)),
            'zcr_std': float(np.std(zcr)),
            'zcr_variance': float(np.var(zcr))
        }
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral features.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of spectral features
        """
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sr,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sr,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )[0]
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=audio,
            sr=self.sr,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )[0]
        
        return {
            'spectral_centroid_mean': float(np.mean(spectral_centroids)),
            'spectral_centroid_std': float(np.std(spectral_centroids)),
            'spectral_rolloff_mean': float(np.mean(spectral_rolloff)),
            'spectral_rolloff_std': float(np.std(spectral_rolloff)),
            'spectral_bandwidth_mean': float(np.mean(spectral_bandwidth)),
            'spectral_bandwidth_std': float(np.std(spectral_bandwidth))
        }
    
    def extract_all_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract all audio features for confidence estimation.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dictionary of all features
        """
        features = {}
        
        # MFCC features
        mfccs = self.extract_mfcc_features(audio)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        
        for i in range(self.n_mfcc):
            features[f'mfcc_{i}_mean'] = float(mfcc_mean[i])
            features[f'mfcc_{i}_std'] = float(mfcc_std[i])
        
        # Pitch features
        pitch_features = self.extract_pitch_features(audio)
        features.update(pitch_features)
        
        # Energy features
        energy_features = self.extract_energy_features(audio)
        features.update(energy_features)
        
        # Spectral features
        spectral_features = self.extract_spectral_features(audio)
        features.update(spectral_features)
        
        return features
    
    def calculate_audio_confidence(self, features: Dict[str, float]) -> float:
        """
        Calculate audio confidence score from features.
        Uses trained ML model if available, otherwise falls back to heuristic.
        
        High confidence indicators:
        - Stable pitch (low variance)
        - Consistent energy levels
        - Clear speech (appropriate spectral characteristics)
        - Moderate speaking rate
        
        Args:
            features: Dictionary of audio features
            
        Returns:
            Audio confidence score (0-1)
        """
        # Try ML model first if available
        if self.model is not None:
            try:
                feature_vector = self._features_to_vector(features)
                confidence = self.model.predict(feature_vector)[0]
                return float(np.clip(confidence, 0.0, 1.0))
            except Exception as e:
                print(f"⚠️ Model prediction failed: {e}")
                print("   Falling back to heuristic calculation...")
        
        # Heuristic fallback (used if model not loaded or prediction fails)
        confidence_scores = []
        
        # 1. Pitch stability (lower variance = higher confidence)
        pitch_var = features.get('pitch_variance', 1000)
        pitch_conf = 1.0 / (1.0 + pitch_var / 1000.0)
        confidence_scores.append(pitch_conf)
        
        # 2. Energy consistency (moderate variance is good)
        rms_var = features.get('rms_variance', 0.1)
        energy_conf = 1.0 / (1.0 + rms_var * 10)
        confidence_scores.append(energy_conf)
        
        # 3. Spectral clarity (higher centroid = clearer speech)
        spectral_centroid = features.get('spectral_centroid_mean', 1000)
        spectral_conf = min(spectral_centroid / 3000.0, 1.0)
        confidence_scores.append(spectral_conf)
        
        # 4. Speaking rate (from ZCR)
        zcr_mean = features.get('zcr_mean', 0.05)
        rate_conf = 1.0 - abs(zcr_mean - 0.05) * 10  # Optimal around 0.05
        rate_conf = np.clip(rate_conf, 0.0, 1.0)
        confidence_scores.append(rate_conf)
        
        # Weighted average
        weights = [0.3, 0.25, 0.25, 0.2]
        audio_confidence = np.average(confidence_scores, weights=weights)
        
        return float(np.clip(audio_confidence, 0.0, 1.0))
    
    def _features_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        """Convert feature dictionary to vector for model prediction."""
        # CRITICAL: The model was trained with features extracted in a specific order
        # We must match that exact order for predictions to work
        
        # Expected feature order (as extracted in train_audio_model.py)
        expected_feature_order = []
        
        # MFCC features (13 mean + 13 std = 26 features)
        for i in range(self.n_mfcc):
            expected_feature_order.append(f'mfcc_{i}_mean')
        for i in range(self.n_mfcc):
            expected_feature_order.append(f'mfcc_{i}_std')
        
        # Pitch features (4 features)
        expected_feature_order.extend(['pitch_mean', 'pitch_std', 'pitch_range', 'pitch_variance'])
        
        # Energy features (6 features)
        expected_feature_order.extend(['rms_mean', 'rms_std', 'rms_variance', 'zcr_mean', 'zcr_std', 'zcr_variance'])
        
        # Spectral features (6 features)
        expected_feature_order.extend([
            'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std',
            'spectral_bandwidth_mean', 'spectral_bandwidth_std'
        ])
        
        # Build feature vector in correct order
        feature_vector = []
        for feature_name in expected_feature_order:
            if feature_name in features:
                value = features[feature_name]
                # Replace NaN or inf values with 0
                if np.isnan(value) or np.isinf(value):
                    value = 0.0
                feature_vector.append(value)
            else:
                # Missing feature - use 0
                feature_vector.append(0.0)
        
        # Should have exactly 38 features (26 MFCC + 4 pitch + 6 energy + 6 spectral)
        if len(feature_vector) != 38:
            print(f"⚠️ Warning: Expected 38 features, got {len(feature_vector)}")
            # Pad or truncate to 38
            if len(feature_vector) < 38:
                feature_vector.extend([0.0] * (38 - len(feature_vector)))
            else:
                feature_vector = feature_vector[:38]
        
        return np.array(feature_vector).reshape(1, -1)
    
    def process_audio_chunk(self, audio: np.ndarray, chunk_duration: float = 2.0) -> Dict:
        """
        Process audio chunk and estimate confidence.
        
        Args:
            audio: Audio signal
            chunk_duration: Duration of audio chunk in seconds
            
        Returns:
            Dictionary with audio confidence results
        """
        start_time = time.time()
        
        if audio is None or len(audio) == 0:
            return {
                'success': False,
                'audio_confidence': 0.0,
                'features': {},
                'latency_ms': 0.0
            }
        
        # Extract features
        features = self.extract_all_features(audio)
        
        # Calculate confidence
        audio_confidence = self.calculate_audio_confidence(features)
        
        # Store in history
        self.feature_history.append(features)
        if len(self.feature_history) > self.history_length:
            self.feature_history.pop(0)
        
        latency = (time.time() - start_time) * 1000
        
        return {
            'success': True,
            'audio_confidence': audio_confidence,
            'features': features,
            'pitch_mean': features.get('pitch_mean', 0.0),
            'energy_mean': features.get('rms_mean', 0.0),
            'latency_ms': latency
        }
    
    def process_audio_file(self, audio_path: str, chunk_duration: float = 2.0) -> list:
        """
        Process entire audio file in chunks.
        
        Args:
            audio_path: Path to audio file
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            List of confidence results for each chunk
        """
        # Load audio
        audio, sr = self.load_audio(audio_path)
        
        if audio is None:
            return []
        
        # Calculate chunk size
        chunk_size = int(chunk_duration * sr)
        
        # Process in chunks
        results = []
        for i in range(0, len(audio), chunk_size):
            chunk = audio[i:i + chunk_size]
            if len(chunk) < chunk_size // 2:  # Skip very short chunks
                continue
            
            result = self.process_audio_chunk(chunk, chunk_duration)
            results.append(result)
        
        return results
    
    def get_confidence_label(self, confidence: float) -> str:
        """
        Convert confidence score to label.
        
        Args:
            confidence: Confidence score (0-1)
            
        Returns:
            Confidence label (Low/Medium/High)
        """
        if confidence < 0.4:
            return "Low"
        elif confidence < 0.7:
            return "Medium"
        else:
            return "High"


# Example usage
if __name__ == "__main__":
    # Initialize detector
    detector = AudioConfidenceDetector()
    
    # Process audio file
    audio_path = "sample_audio.wav"
    
    # Load and process
    audio, sr = detector.load_audio(audio_path)
    
    if audio is not None:
        result = detector.process_audio_chunk(audio)
        
        print(f"Audio Confidence: {result['audio_confidence']:.2%}")
        print(f"Confidence Label: {detector.get_confidence_label(result['audio_confidence'])}")
        print(f"Processing Time: {result['latency_ms']:.2f}ms")
        print(f"\nKey Features:")
        print(f"  Pitch Mean: {result['pitch_mean']:.2f} Hz")
        print(f"  Energy Mean: {result['energy_mean']:.4f}")
    else:
        print("Failed to load audio file")
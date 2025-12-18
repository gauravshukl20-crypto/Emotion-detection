"""
Real-time audio capture and processing module using PyAudio.
Captures microphone input and feeds it to the audio confidence model.
"""

import numpy as np
import threading
import queue
import time
from typing import Optional, Callable
import warnings

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    warnings.warn("PyAudio not installed. Install with: pip install pyaudio")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    warnings.warn("librosa not installed. Install with: pip install librosa")


class AudioCaptureStream:
    """
    Real-time audio capture from microphone with buffering and feature extraction.
    
    Features:
    - Continuous microphone capture
    - Fixed-size audio buffer for processing
    - Thread-safe queuing
    - Automatic resampling to target sample rate
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration: float = 2.0,
        channels: int = 1,
        format_type: int = None,
        device_index: Optional[int] = None
    ):
        """
        Initialize audio capture stream.
        
        Args:
            sample_rate: Target sample rate (Hz). Default 16000 for speech
            chunk_duration: Duration of each audio chunk (seconds)
            channels: Number of audio channels (1=mono, 2=stereo)
            format_type: PyAudio format (default: paInt16)
            device_index: Specific microphone device index (None = default device)
        """
        if not PYAUDIO_AVAILABLE:
            raise ImportError("PyAudio is required. Install with: pip install pyaudio")
        
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        self.channels = channels
        self.format_type = format_type or pyaudio.paInt16
        self.device_index = device_index
        
        # PyAudio instance
        self.pyaudio_instance = None
        self.stream = None
        
        # Threading
        self.capture_thread = None
        self.is_capturing = False
        self.audio_queue = queue.Queue(maxsize=10)  # Buffer up to 10 chunks
        
        # Audio buffer
        self.audio_buffer = np.array([], dtype=np.float32)
        self.buffer_lock = threading.Lock()
        
        # Statistics
        self.frames_captured = 0
        self.dropped_frames = 0
        
    def start(self):
        """Start audio capture in background thread."""
        if self.is_capturing:
            print("Audio capture already running")
            return
        
        # Initialize PyAudio
        self.pyaudio_instance = pyaudio.PyAudio()
        
        # Get device info
        if self.device_index is not None:
            device_info = self.pyaudio_instance.get_device_info_by_index(self.device_index)
            print(f"Using device: {device_info['name']}")
        
        # Open audio stream
        try:
            self.stream = self.pyaudio_instance.open(
                format=self.format_type,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=1024,  # Small buffer for low latency
                stream_callback=self._audio_callback
            )
            
            self.is_capturing = True
            self.stream.start_stream()
            
            # Start processing thread
            self.capture_thread = threading.Thread(target=self._process_audio_loop, daemon=True)
            self.capture_thread.start()
            
            print(f"✓ Audio capture started (rate={self.sample_rate}Hz, channels={self.channels})")
            
        except Exception as e:
            print(f"❌ Error starting audio capture: {e}")
            self.cleanup()
            raise
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """
        PyAudio callback - called in separate thread for each audio chunk.
        
        Args:
            in_data: Raw audio bytes
            frame_count: Number of frames
            time_info: Timestamp info
            status: Status flags
        
        Returns:
            Tuple (None, pyaudio.paContinue)
        """
        if status:
            print(f"Audio callback status: {status}")
        
        try:
            # Convert bytes to numpy array
            audio_data = np.frombuffer(in_data, dtype=np.int16)
            
            # Convert to float32 in range [-1.0, 1.0]
            audio_data = audio_data.astype(np.float32) / 32768.0
            
            # Put in queue (non-blocking)
            try:
                self.audio_queue.put_nowait(audio_data)
            except queue.Full:
                self.dropped_frames += 1
                # Remove oldest and add new
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(audio_data)
                except:
                    pass
        
        except Exception as e:
            print(f"Error in audio callback: {e}")
        
        return (None, pyaudio.paContinue)
    
    def _process_audio_loop(self):
        """Background thread that processes queued audio chunks."""
        print("Audio processing thread started")
        
        while self.is_capturing:
            try:
                # Get audio chunk from queue (blocking with timeout)
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Add to buffer
                with self.buffer_lock:
                    self.audio_buffer = np.concatenate([self.audio_buffer, audio_chunk])
                    
                    # Keep buffer size manageable (max 10 seconds)
                    max_buffer_size = self.sample_rate * 10
                    if len(self.audio_buffer) > max_buffer_size:
                        self.audio_buffer = self.audio_buffer[-max_buffer_size:]
                
                self.frames_captured += len(audio_chunk)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error processing audio: {e}")
                time.sleep(0.1)
    
    def get_audio_chunk(self, duration: Optional[float] = None) -> Optional[np.ndarray]:
        """
        Get the most recent audio chunk of specified duration.
        
        Args:
            duration: Duration in seconds (None = use chunk_duration)
        
        Returns:
            Audio array as float32 in range [-1.0, 1.0], or None if insufficient data
        """
        if duration is None:
            duration = self.chunk_duration
        
        required_samples = int(self.sample_rate * duration)
        
        with self.buffer_lock:
            if len(self.audio_buffer) < required_samples:
                return None
            
            # Get most recent chunk
            audio_chunk = self.audio_buffer[-required_samples:].copy()
        
        return audio_chunk
    
    def stop(self):
        """Stop audio capture."""
        print("Stopping audio capture...")
        self.is_capturing = False
        
        # Wait for processing thread
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        
        # Stop stream
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        # Cleanup PyAudio
        if self.pyaudio_instance:
            self.pyaudio_instance.terminate()
        
        print(f"✓ Audio capture stopped (captured={self.frames_captured} frames, dropped={self.dropped_frames})")
    
    def cleanup(self):
        """Clean up resources."""
        self.stop()
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()
    
    @staticmethod
    def list_audio_devices():
        """List all available audio input devices."""
        if not PYAUDIO_AVAILABLE:
            print("PyAudio not installed")
            return []
        
        p = pyaudio.PyAudio()
        devices = []
        
        print("\n=== Available Audio Devices ===")
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:  # Input device
                devices.append({
                    'index': i,
                    'name': info['name'],
                    'channels': info['maxInputChannels'],
                    'sample_rate': int(info['defaultSampleRate'])
                })
                print(f"[{i}] {info['name']}")
                print(f"    Channels: {info['maxInputChannels']}, Rate: {int(info['defaultSampleRate'])}Hz")
        
        p.terminate()
        return devices


class RealTimeAudioProcessor:
    """
    Processes audio chunks and extracts features for confidence prediction.
    Works in conjunction with AudioCaptureStream and AudioConfidenceDetector.
    """
    
    def __init__(
        self,
        audio_confidence_detector,
        sample_rate: int = 16000,
        chunk_duration: float = 2.0
    ):
        """
        Initialize processor.
        
        Args:
            audio_confidence_detector: Instance of AudioConfidenceDetector
            sample_rate: Sample rate (must match capture stream)
            chunk_duration: Processing chunk duration (seconds)
        """
        self.detector = audio_confidence_detector
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        
        # Confidence history for smoothing
        self.confidence_history = []
        self.max_history = 5  # Keep last 5 predictions
        
        # Statistics
        self.predictions_made = 0
        self.avg_confidence = 0.0
    
    def process_audio_chunk(self, audio_chunk: np.ndarray) -> dict:
        """
        Process a single audio chunk and predict confidence.
        
        Args:
            audio_chunk: Audio data as float32 array in [-1.0, 1.0]
        
        Returns:
            Dict with confidence prediction and metadata
        """
        if audio_chunk is None or len(audio_chunk) == 0:
            return {
                'success': False,
                'confidence': 0.0,
                'reason': 'No audio data'
            }
        
        try:
            # Extract features (use detector's method if available)
            if hasattr(self.detector, 'extract_features_from_audio'):
                features = self.detector.extract_features_from_audio(audio_chunk, self.sample_rate)
            else:
                # Fallback: basic features
                features = self._extract_basic_features(audio_chunk)
            
            # Predict confidence
            if hasattr(self.detector, 'predict_confidence'):
                confidence = self.detector.predict_confidence(features)
            else:
                # Fallback: use RMS energy as proxy
                confidence = min(1.0, np.sqrt(np.mean(audio_chunk ** 2)) * 5.0)
            
            # Add to history
            self.confidence_history.append(confidence)
            if len(self.confidence_history) > self.max_history:
                self.confidence_history.pop(0)
            
            # Smoothed confidence
            smoothed_confidence = np.mean(self.confidence_history)
            
            # Update statistics
            self.predictions_made += 1
            self.avg_confidence = (
                (self.avg_confidence * (self.predictions_made - 1) + confidence) / 
                self.predictions_made
            )
            
            return {
                'success': True,
                'confidence': float(confidence),
                'smoothed_confidence': float(smoothed_confidence),
                'audio_level': float(np.max(np.abs(audio_chunk))),
                'chunk_duration': len(audio_chunk) / self.sample_rate,
                'predictions_made': self.predictions_made
            }
            
        except Exception as e:
            print(f"Error processing audio chunk: {e}")
            return {
                'success': False,
                'confidence': 0.0,
                'reason': str(e)
            }
    
    def _extract_basic_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract basic audio features as fallback.
        
        Args:
            audio: Audio array
        
        Returns:
            Feature vector
        """
        features = []
        
        # Energy features
        rms = np.sqrt(np.mean(audio ** 2))
        features.append(rms)
        
        # Zero crossing rate
        zero_crossings = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))
        features.append(zero_crossings)
        
        # Basic spectral features (if librosa available)
        if LIBROSA_AVAILABLE:
            try:
                # MFCCs
                mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
                features.extend(np.mean(mfccs, axis=1))
                features.extend(np.std(mfccs, axis=1))
            except:
                pass
        
        return np.array(features)


# Example usage
if __name__ == "__main__":
    print("=== Audio Capture Module Test ===\n")
    
    # List available devices
    AudioCaptureStream.list_audio_devices()
    
    print("\n=== Testing Audio Capture ===")
    
    if PYAUDIO_AVAILABLE:
        try:
            # Create capture stream
            capture = AudioCaptureStream(
                sample_rate=16000,
                chunk_duration=2.0,
                channels=1
            )
            
            # Start capture
            capture.start()
            
            # Capture for 10 seconds
            print("\nCapturing audio for 10 seconds...")
            for i in range(5):
                time.sleep(2.0)
                
                # Get audio chunk
                audio_chunk = capture.get_audio_chunk(duration=2.0)
                
                if audio_chunk is not None:
                    rms = np.sqrt(np.mean(audio_chunk ** 2))
                    peak = np.max(np.abs(audio_chunk))
                    print(f"Chunk {i+1}: length={len(audio_chunk)}, RMS={rms:.4f}, peak={peak:.4f}")
                else:
                    print(f"Chunk {i+1}: No data yet")
            
            # Stop capture
            capture.stop()
            
            print("\n✓ Test completed successfully!")
            
        except Exception as e:
            print(f"\n❌ Test failed: {e}")
    else:
        print("\n⚠️ PyAudio not installed. Install with:")
        print("   pip install pyaudio")
        print("\n   On Windows, you may need to install from wheel:")
        print("   pip install pipwin")
        print("   pipwin install pyaudio")

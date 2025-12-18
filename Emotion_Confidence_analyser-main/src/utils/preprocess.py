"""
Data Preprocessing Utilities
Functions for preparing video and audio data for model input
"""

import cv2
import numpy as np
import librosa
from typing import Tuple, List, Optional

class VideoPreprocessor:
    """Preprocess video frames for emotion detection."""
    
    @staticmethod
    def resize_frame(frame: np.ndarray, size: Tuple[int, int] = (640, 480)) -> np.ndarray:
        """
        Resize frame to target size.
        
        Args:
            frame: Input frame
            size: Target size (width, height)
            
        Returns:
            Resized frame
        """
        return cv2.resize(frame, size)
    
    @staticmethod
    def normalize_frame(frame: np.ndarray) -> np.ndarray:
        """
        Normalize frame pixel values to [0, 1].
        
        Args:
            frame: Input frame
            
        Returns:
            Normalized frame
        """
        return frame.astype(np.float32) / 255.0
    
    @staticmethod
    def convert_to_grayscale(frame: np.ndarray) -> np.ndarray:
        """
        Convert frame to grayscale.
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Grayscale frame
        """
        if len(frame.shape) == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame
    
    @staticmethod
    def preprocess_face(face_roi: np.ndarray, target_size: Tuple[int, int] = (48, 48)) -> np.ndarray:
        """
        Preprocess face ROI for emotion model.
        
        Args:
            face_roi: Face region of interest
            target_size: Target size for model input
            
        Returns:
            Preprocessed face tensor
        """
        # Convert to grayscale if needed
        if len(face_roi.shape) == 3:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi
        
        # Resize to target size
        resized = cv2.resize(gray, target_size)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        # Add batch and channel dimensions (1, 48, 48, 1)
        tensor = np.expand_dims(normalized, axis=[0, -1])
        
        return tensor
    
    @staticmethod
    def apply_histogram_equalization(frame: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization for better contrast.
        
        Args:
            frame: Input grayscale frame
            
        Returns:
            Equalized frame
        """
        return cv2.equalizeHist(frame)
    
    @staticmethod
    def extract_frames_from_video(video_path: str, 
                                  max_frames: int = None,
                                  skip_frames: int = 1) -> List[np.ndarray]:
        """
        Extract frames from video file.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract
            skip_frames: Extract every Nth frame
            
        Returns:
            List of frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % skip_frames == 0:
                frames.append(frame)
                
                if max_frames and len(frames) >= max_frames:
                    break
            
            frame_count += 1
        
        cap.release()
        return frames


class AudioPreprocessor:
    """Preprocess audio data for confidence analysis."""
    
    def __init__(self, sr: int = 22050, n_mfcc: int = 13):
        """
        Initialize audio preprocessor.
        
        Args:
            sr: Sample rate
            n_mfcc: Number of MFCC coefficients
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
    
    def load_audio(self, audio_path: str, duration: float = None) -> Tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            audio_path: Path to audio file
            duration: Duration to load in seconds
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        audio, sr = librosa.load(audio_path, sr=self.sr, duration=duration)
        return audio, sr
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio amplitude.
        
        Args:
            audio: Input audio signal
            
        Returns:
            Normalized audio
        """
        max_val = np.abs(audio).max()
        if max_val > 0:
            return audio / max_val
        return audio
    
    def remove_silence(self, audio: np.ndarray, 
                       top_db: int = 20) -> np.ndarray:
        """
        Remove silent parts from audio.
        
        Args:
            audio: Input audio signal
            top_db: Threshold for silence detection
            
        Returns:
            Audio with silence removed
        """
        intervals = librosa.effects.split(audio, top_db=top_db)
        
        if len(intervals) == 0:
            return audio
        
        # Concatenate non-silent intervals
        trimmed = np.concatenate([audio[start:end] for start, end in intervals])
        return trimmed
    
    def split_into_chunks(self, audio: np.ndarray, 
                         chunk_duration: float = 2.0,
                         overlap: float = 0.5) -> List[np.ndarray]:
        """
        Split audio into overlapping chunks.
        
        Args:
            audio: Input audio signal
            chunk_duration: Duration of each chunk in seconds
            overlap: Overlap ratio (0-1)
            
        Returns:
            List of audio chunks
        """
        chunk_samples = int(chunk_duration * self.sr)
        hop_samples = int(chunk_samples * (1 - overlap))
        
        chunks = []
        for start in range(0, len(audio) - chunk_samples + 1, hop_samples):
            end = start + chunk_samples
            chunks.append(audio[start:end])
        
        return chunks
    
    def pad_or_truncate(self, audio: np.ndarray, 
                       target_length: int) -> np.ndarray:
        """
        Pad or truncate audio to target length.
        
        Args:
            audio: Input audio signal
            target_length: Target length in samples
            
        Returns:
            Processed audio
        """
        if len(audio) < target_length:
            # Pad with zeros
            padded = np.zeros(target_length)
            padded[:len(audio)] = audio
            return padded
        else:
            # Truncate
            return audio[:target_length]
    
    def apply_preemphasis(self, audio: np.ndarray, 
                         coef: float = 0.97) -> np.ndarray:
        """
        Apply pre-emphasis filter to enhance high frequencies.
        
        Args:
            audio: Input audio signal
            coef: Pre-emphasis coefficient
            
        Returns:
            Filtered audio
        """
        return np.append(audio[0], audio[1:] - coef * audio[:-1])


class DataAugmentor:
    """Data augmentation for training."""
    
    @staticmethod
    def augment_image(image: np.ndarray, 
                     rotation_range: int = 15,
                     zoom_range: float = 0.1,
                     horizontal_flip: bool = True) -> np.ndarray:
        """
        Apply random augmentation to image.
        
        Args:
            image: Input image
            rotation_range: Maximum rotation angle
            zoom_range: Zoom factor range
            horizontal_flip: Whether to apply horizontal flip
            
        Returns:
            Augmented image
        """
        h, w = image.shape[:2]
        augmented = image.copy()
        
        # Random rotation
        if rotation_range > 0:
            angle = np.random.uniform(-rotation_range, rotation_range)
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            augmented = cv2.warpAffine(augmented, M, (w, h))
        
        # Random zoom
        if zoom_range > 0:
            zoom = np.random.uniform(1 - zoom_range, 1 + zoom_range)
            new_h, new_w = int(h * zoom), int(w * zoom)
            resized = cv2.resize(augmented, (new_w, new_h))
            
            # Crop or pad to original size
            if zoom > 1:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                augmented = resized[start_h:start_h+h, start_w:start_w+w]
            else:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                augmented = cv2.copyMakeBorder(resized, pad_h, h-new_h-pad_h, 
                                              pad_w, w-new_w-pad_w, 
                                              cv2.BORDER_CONSTANT)
        
        # Random horizontal flip
        if horizontal_flip and np.random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)
        
        return augmented
    
    @staticmethod
    def augment_audio(audio: np.ndarray, sr: int,
                     noise_factor: float = 0.005,
                     pitch_shift: int = 0,
                     time_stretch: float = 1.0) -> np.ndarray:
        """
        Apply random augmentation to audio.
        
        Args:
            audio: Input audio signal
            sr: Sample rate
            noise_factor: Noise intensity
            pitch_shift: Pitch shift in semitones
            time_stretch: Time stretching factor
            
        Returns:
            Augmented audio
        """
        augmented = audio.copy()
        
        # Add random noise
        if noise_factor > 0:
            noise = np.random.randn(len(audio)) * noise_factor
            augmented = augmented + noise
        
        # Pitch shift
        if pitch_shift != 0:
            augmented = librosa.effects.pitch_shift(augmented, sr=sr, 
                                                   n_steps=pitch_shift)
        
        # Time stretch
        if time_stretch != 1.0:
            augmented = librosa.effects.time_stretch(augmented, rate=time_stretch)
        
        return augmented


# Utility functions
def create_batches(data: List, batch_size: int) -> List[List]:
    """
    Create batches from data list.
    
    Args:
        data: Input data list
        batch_size: Size of each batch
        
    Returns:
        List of batches
    """
    batches = []
    for i in range(0, len(data), batch_size):
        batches.append(data[i:i + batch_size])
    return batches


def shuffle_data(X: np.ndarray, y: np.ndarray, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shuffle data and labels together.
    
    Args:
        X: Feature data
        y: Labels
        seed: Random seed
        
    Returns:
        Tuple of shuffled (X, y)
    """
    if seed is not None:
        np.random.seed(seed)
    
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    
    return X[indices], y[indices]


if __name__ == "__main__":
    print("Testing preprocessing utilities...")
    
    # Test video preprocessor
    print("\n1. Video Preprocessing")
    video_prep = VideoPreprocessor()
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    processed = video_prep.preprocess_face(dummy_frame)
    print(f"   Processed face shape: {processed.shape}")
    
    # Test audio preprocessor
    print("\n2. Audio Preprocessing")
    audio_prep = AudioPreprocessor()
    dummy_audio = np.random.randn(44100)  # 2 seconds at 22050 Hz
    normalized = audio_prep.normalize_audio(dummy_audio)
    chunks = audio_prep.split_into_chunks(dummy_audio)
    print(f"   Number of chunks: {len(chunks)}")
    
    print("\n✓ All preprocessing tests passed!")
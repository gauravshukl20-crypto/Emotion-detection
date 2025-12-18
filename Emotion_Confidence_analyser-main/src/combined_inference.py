"""
Combined Inference Module
Integrates video emotion detection and audio confidence analysis
"""

import numpy as np
import cv2
from typing import Dict, Tuple, Optional
import time
from collections import deque

class CombinedInference:
    """
    Combines video emotion detection and audio confidence estimation
    to provide comprehensive emotion and confidence analysis.
    """
    
    def __init__(self, 
                 video_detector=None,
                 audio_detector=None,
                 visual_weight: float = 0.6,
                 audio_weight: float = 0.4):
        """
        Initialize combined inference system.
        
        Args:
            video_detector: VideoEmotionDetector instance
            audio_detector: AudioConfidenceDetector instance
            visual_weight: Weight for visual confidence (0-1)
            audio_weight: Weight for audio confidence (0-1)
        """
        self.video_detector = video_detector
        self.audio_detector = audio_detector
        
        # Confidence weights
        self.visual_weight = visual_weight
        self.audio_weight = audio_weight
        
        # Result history for smoothing
        self.result_history = deque(maxlen=30)
        
        # Performance metrics
        self.frame_count = 0
        self.total_latency = 0.0
        self.emotion_counts = {}
    
    def set_weights(self, visual_weight: float, audio_weight: float = None):
        """
        Update confidence calculation weights.
        
        Args:
            visual_weight: Weight for visual confidence
            audio_weight: Weight for audio confidence (auto-calculated if None)
        """
        self.visual_weight = visual_weight
        self.audio_weight = audio_weight if audio_weight is not None else (1.0 - visual_weight)
        
        # Normalize weights
        total = self.visual_weight + self.audio_weight
        if total > 0:
            self.visual_weight /= total
            self.audio_weight /= total
    
    def calculate_combined_confidence(self,
                                     visual_confidence: float,
                                     audio_confidence: float) -> float:
        """
        Calculate combined confidence score from visual and audio components.
        
        Args:
            visual_confidence: Visual confidence score (0-1)
            audio_confidence: Audio confidence score (0-1)
            
        Returns:
            Combined confidence score (0-1)
        """
        combined = (self.visual_weight * visual_confidence + 
                   self.audio_weight * audio_confidence)
        
        return float(np.clip(combined, 0.0, 1.0))
    
    def smooth_results(self, current_result: Dict, window_size: int = 5) -> Dict:
        """
        Apply temporal smoothing to results for stability.
        
        Args:
            current_result: Current frame results
            window_size: Number of frames to average
            
        Returns:
            Smoothed results
        """
        self.result_history.append(current_result)
        
        if len(self.result_history) < 3:
            return current_result
        
        # Get recent results
        recent_results = list(self.result_history)[-window_size:]
        
        # Smooth confidence scores
        visual_confs = [r.get('visual_confidence', 0) for r in recent_results]
        audio_confs = [r.get('audio_confidence', 0) for r in recent_results]
        combined_confs = [r.get('combined_confidence', 0) for r in recent_results]
        
        smoothed = current_result.copy()
        smoothed['visual_confidence'] = np.mean(visual_confs)
        smoothed['audio_confidence'] = np.mean(audio_confs)
        smoothed['combined_confidence'] = np.mean(combined_confs)
        
        # Smooth emotion probabilities if available
        if 'emotion_probs' in current_result:
            emotion_probs_list = [r.get('emotion_probs', np.zeros(7)) 
                                 for r in recent_results if 'emotion_probs' in r]
            if emotion_probs_list:
                smoothed['emotion_probs'] = np.mean(emotion_probs_list, axis=0)
                smoothed['emotion'] = ['angry', 'disgusted', 'fearful', 'happy', 
                                      'neutral', 'sad', 'surprised'][smoothed['emotion_probs'].argmax()]
        
        return smoothed
    
    def process_frame_with_audio(self,
                                 frame: np.ndarray,
                                 audio_chunk: np.ndarray = None,
                                 draw_overlays: bool = True,
                                 apply_smoothing: bool = True) -> Dict:
        """
        Process video frame with corresponding audio chunk.
        
        Args:
            frame: Video frame (BGR)
            audio_chunk: Corresponding audio data (optional)
            draw_overlays: Whether to draw results on frame
            apply_smoothing: Whether to apply temporal smoothing
            
        Returns:
            Dictionary with combined results
        """
        start_time = time.time()
        
        result = {
            'success': False,
            'emotion': 'none',
            'emotion_probs': np.zeros(7),
            'visual_confidence': 0.0,
            'audio_confidence': 0.0,
            'combined_confidence': 0.0,
            'frame': frame,
            'latency_ms': 0.0
        }
        
        # Process video
        if self.video_detector is not None:
            video_result = self.video_detector.process_frame(frame, draw_landmarks=draw_overlays)
            
            if video_result['success']:
                result['success'] = True
                result['emotion'] = video_result['emotion']
                result['emotion_probs'] = video_result['emotion_probs']
                result['visual_confidence'] = video_result['visual_confidence']
                result['frame'] = video_result['annotated_frame']
                
                # Update emotion counts
                emotion = result['emotion']
                self.emotion_counts[emotion] = self.emotion_counts.get(emotion, 0) + 1
        
        # Process audio
        if self.audio_detector is not None and audio_chunk is not None and len(audio_chunk) > 0:
            audio_result = self.audio_detector.process_audio_chunk(audio_chunk)
            
            if audio_result['success']:
                result['audio_confidence'] = audio_result['audio_confidence']
                result['audio_features'] = audio_result['features']
        
        # Calculate combined confidence
        result['combined_confidence'] = self.calculate_combined_confidence(
            result['visual_confidence'],
            result['audio_confidence']
        )
        
        # Apply smoothing if requested
        if apply_smoothing:
            result = self.smooth_results(result)
        
        # Draw overlays
        if draw_overlays and result['success']:
            result['frame'] = self.draw_overlays(
                result['frame'],
                result['emotion'],
                result['visual_confidence'],
                result['audio_confidence'],
                result['combined_confidence']
            )
        
        # Update metrics
        latency = (time.time() - start_time) * 1000
        result['latency_ms'] = latency
        self.frame_count += 1
        self.total_latency += latency
        
        return result
    
    def draw_overlays(self,
                     frame: np.ndarray,
                     emotion: str,
                     visual_conf: float,
                     audio_conf: float,
                     combined_conf: float) -> np.ndarray:
        """
        Draw emotion and confidence overlays on frame.
        
        Args:
            frame: Input frame
            emotion: Detected emotion
            visual_conf: Visual confidence score
            audio_conf: Audio confidence score
            combined_conf: Combined confidence score
            
        Returns:
            Frame with overlays
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # Create semi-transparent overlay panel
        overlay = annotated.copy()
        panel_height = 180
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        
        # Emotion text
        emotion_text = f"EMOTION: {emotion.upper()}"
        cv2.putText(annotated, emotion_text, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        
        # Confidence bars
        bar_width = 300
        bar_height = 25
        bar_x = 20
        
        # Visual confidence
        cv2.putText(annotated, f"Visual: {visual_conf:.1%}", (bar_x, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        self._draw_confidence_bar(annotated, bar_x, 95, bar_width, bar_height,
                                 visual_conf, (100, 255, 100))
        
        # Audio confidence
        cv2.putText(annotated, f"Audio: {audio_conf:.1%}", (bar_x, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        self._draw_confidence_bar(annotated, bar_x, 145, bar_width, bar_height,
                                 audio_conf, (255, 200, 100))
        
        # Combined confidence (larger, highlighted)
        combined_text = f"COMBINED: {combined_conf:.1%}"
        cv2.putText(annotated, combined_text, (w - 350, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        
        # Confidence level indicator
        if combined_conf >= 0.7:
            level = "HIGH"
            color = (0, 255, 0)
        elif combined_conf >= 0.4:
            level = "MEDIUM"
            color = (0, 255, 255)
        else:
            level = "LOW"
            color = (0, 0, 255)
        
        cv2.putText(annotated, level, (w - 350, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        return annotated
    
    def _draw_confidence_bar(self,
                            frame: np.ndarray,
                            x: int, y: int,
                            width: int, height: int,
                            confidence: float,
                            color: Tuple[int, int, int]):
        """Draw a confidence bar visualization."""
        # Background bar
        cv2.rectangle(frame, (x, y), (x + width, y + height), (50, 50, 50), -1)
        
        # Filled bar based on confidence
        fill_width = int(width * confidence)
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 2)
    
    def get_statistics(self) -> Dict:
        """
        Get performance and analysis statistics.
        
        Returns:
            Dictionary with statistics
        """
        avg_latency = self.total_latency / max(self.frame_count, 1)
        
        # Calculate dominant emotion
        dominant_emotion = "none"
        max_count = 0
        for emotion, count in self.emotion_counts.items():
            if count > max_count:
                max_count = count
                dominant_emotion = emotion
        
        # Calculate average confidence from history
        if len(self.result_history) > 0:
            recent_results = list(self.result_history)
            avg_visual_conf = np.mean([r.get('visual_confidence', 0) for r in recent_results])
            avg_audio_conf = np.mean([r.get('audio_confidence', 0) for r in recent_results])
            avg_combined_conf = np.mean([r.get('combined_confidence', 0) for r in recent_results])
        else:
            avg_visual_conf = 0.0
            avg_audio_conf = 0.0
            avg_combined_conf = 0.0
        
        return {
            'total_frames': self.frame_count,
            'average_latency_ms': avg_latency,
            'fps': 1000.0 / max(avg_latency, 1),
            'dominant_emotion': dominant_emotion,
            'emotion_counts': self.emotion_counts,
            'avg_visual_confidence': avg_visual_conf,
            'avg_audio_confidence': avg_audio_conf,
            'avg_combined_confidence': avg_combined_conf,
            'visual_weight': self.visual_weight,
            'audio_weight': self.audio_weight
        }
    
    def reset_statistics(self):
        """Reset all statistics and history."""
        self.frame_count = 0
        self.total_latency = 0.0
        self.emotion_counts = {}
        self.result_history.clear()
    
    def export_results(self, output_path: str):
        """
        Export analysis results to file.
        
        Args:
            output_path: Path to output file (CSV or JSON)
        """
        import pandas as pd
        import json
        from pathlib import Path
        
        stats = self.get_statistics()
        
        # Convert to DataFrame
        results_data = []
        for i, result in enumerate(self.result_history):
            results_data.append({
                'frame': i,
                'emotion': result.get('emotion', 'none'),
                'visual_confidence': result.get('visual_confidence', 0.0),
                'audio_confidence': result.get('audio_confidence', 0.0),
                'combined_confidence': result.get('combined_confidence', 0.0),
                'latency_ms': result.get('latency_ms', 0.0)
            })
        
        df = pd.DataFrame(results_data)
        
        # Save based on file extension
        ext = Path(output_path).suffix.lower()
        
        if ext == '.csv':
            df.to_csv(output_path, index=False)
        elif ext == '.json':
            output_data = {
                'statistics': stats,
                'results': df.to_dict('records')
            }
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        
        print(f"✓ Results exported to {output_path}")


class VideoProcessor:
    """
    Process complete videos with combined emotion and confidence analysis.
    """
    
    def __init__(self, combined_inference: CombinedInference):
        """
        Initialize video processor.
        
        Args:
            combined_inference: CombinedInference instance
        """
        self.combined_inference = combined_inference
    
    def process_video(self,
                     video_path: str,
                     output_path: str = None,
                     frame_skip: int = 3,
                     show_progress: bool = True) -> Dict:
        """
        Process entire video file.
        
        Args:
            video_path: Path to input video
            output_path: Optional path for output video with annotations
            frame_skip: Process every Nth frame (for performance)
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary with processing results
        """
        import cv2
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # Setup output video writer if requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Reset statistics
        self.combined_inference.reset_statistics()
        
        # Process frames
        frame_idx = 0
        processed_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Skip frames for performance
            if frame_idx % frame_skip != 0:
                if out:
                    out.write(frame)
                frame_idx += 1
                continue
            
            # Process frame
            result = self.combined_inference.process_frame_with_audio(
                frame,
                audio_chunk=None,  # Audio sync would be implemented here
                draw_overlays=True
            )
            
            # Write annotated frame
            if out and result['success']:
                out.write(result['frame'])
            
            processed_count += 1
            
            # Show progress
            if show_progress and processed_count % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames)")
            
            frame_idx += 1
        
        # Cleanup
        cap.release()
        if out:
            out.release()
        
        # Get final statistics
        stats = self.combined_inference.get_statistics()
        
        print(f"\n✓ Processing complete!")
        print(f"  Frames processed: {processed_count}")
        print(f"  Average latency: {stats['average_latency_ms']:.2f}ms")
        print(f"  Average FPS: {stats['fps']:.2f}")
        print(f"  Dominant emotion: {stats['dominant_emotion']}")
        
        return stats
    
    def process_webcam(self, 
                      frame_skip: int = 1,
                      display: bool = True) -> None:
        """
        Process webcam stream in real-time.
        
        Args:
            frame_skip: Process every Nth frame
            display: Whether to display results
        """
        import cv2
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            raise ValueError("Failed to open webcam")
        
        print("Starting webcam... Press 'q' to quit, 's' to save statistics")
        
        self.combined_inference.reset_statistics()
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Skip frames
            if frame_idx % frame_skip != 0:
                if display:
                    cv2.imshow('Emotion & Confidence Analysis', frame)
                frame_idx += 1
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Process frame
            result = self.combined_inference.process_frame_with_audio(
                frame,
                audio_chunk=None,
                draw_overlays=True
            )
            
            # Display
            if display and result['success']:
                cv2.imshow('Emotion & Confidence Analysis', result['frame'])
                
                # Show stats in console periodically
                if frame_idx % 90 == 0:
                    stats = self.combined_inference.get_statistics()
                    print(f"\nCurrent Stats:")
                    print(f"  Emotion: {result['emotion']}")
                    print(f"  Combined Confidence: {result['combined_confidence']:.2%}")
                    print(f"  FPS: {stats['fps']:.2f}")
            
            frame_idx += 1
            
            # Handle keypresses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                stats = self.combined_inference.get_statistics()
                print("\n" + "="*50)
                print("SESSION STATISTICS")
                print("="*50)
                for key, value in stats.items():
                    print(f"{key}: {value}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Final statistics
        final_stats = self.combined_inference.get_statistics()
        print("\n" + "="*50)
        print("FINAL STATISTICS")
        print("="*50)
        print(f"Total frames: {final_stats['total_frames']}")
        print(f"Average latency: {final_stats['average_latency_ms']:.2f}ms")
        print(f"Average FPS: {final_stats['fps']:.2f}")
        print(f"Dominant emotion: {final_stats['dominant_emotion']}")
        print(f"Average combined confidence: {final_stats['avg_combined_confidence']:.2%}")


# Example usage
if __name__ == "__main__":
    from video_emotion import VideoEmotionDetector
    from audio_confidence import AudioConfidenceDetector
    
    # Initialize detectors
    video_detector = VideoEmotionDetector()
    audio_detector = AudioConfidenceDetector()
    
    # Create combined inference
    combined = CombinedInference(
        video_detector=video_detector,
        audio_detector=audio_detector,
        visual_weight=0.6,
        audio_weight=0.4
    )
    
    # Create video processor
    processor = VideoProcessor(combined)
    
    # Process webcam (or use processor.process_video() for video files)
    processor.process_webcam(frame_skip=2, display=True)
"""
Video Emotion Detection Module
Handles face detection, landmark extraction, and emotion classification
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Dict, Optional
import time


class VideoEmotionDetector:
    """
    Detects emotions from video frames using MediaPipe for face detection
    and a lightweight CNN for emotion classification.
    """

    def __init__(self, model_path: str = None, confidence_threshold: float = 0.5):
        """
        Initialize the video emotion detector.

        Args:
            model_path: Path to the TFLite emotion model
            confidence_threshold: Minimum confidence for face detection
        """
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=confidence_threshold,
            min_tracking_confidence=confidence_threshold
        )

        # Emotion labels
        self.emotions = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']

        # Load emotion model (placeholder for actual TFLite model)
        self.model_path = model_path
        self.model = None
        if model_path:
            self._load_model(model_path)

        # For tracking confidence metrics
        self.gaze_history = []
        self.pose_history = []
        self.emotion_history = []
        self.history_length = 30  # frames
        
        # Temporal smoothing for stable predictions
        self.emotion_probs_history = []
        self.smoothing_window = 5  # frames to average
        self.confidence_history_smooth = []

    def _load_model(self, model_path: str):
        """Load TFLite model for emotion classification."""
        try:
            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.model = self.interpreter
            print(f"✓ Loaded emotion model from {model_path}")
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            self.model = None

    def detect_face_landmarks(self, frame: np.ndarray) -> Optional[Dict]:
        """Detect facial landmarks using MediaPipe."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        landmarks_dict = self._extract_key_landmarks(face_landmarks, frame.shape)

        return {
            'landmarks': face_landmarks,
            'key_points': landmarks_dict,
            'frame_shape': frame.shape
        }

    def _extract_key_landmarks(self, face_landmarks, frame_shape) -> Dict:
        """Extract specific landmarks for confidence calculation."""
        h, w = frame_shape[:2]

        LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 157, 173]
        RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398]
        MOUTH_INDICES = [61, 291, 0, 17, 269]
        NOSE_TIP = 1
        CHIN = 152
        FOREHEAD = 10

        landmarks_dict = {
            'left_eye': [],
            'right_eye': [],
            'mouth': [],
            'nose': None,
            'chin': None,
            'forehead': None
        }

        for idx in LEFT_EYE_INDICES:
            lm = face_landmarks.landmark[idx]
            landmarks_dict['left_eye'].append((int(lm.x * w), int(lm.y * h)))

        for idx in RIGHT_EYE_INDICES:
            lm = face_landmarks.landmark[idx]
            landmarks_dict['right_eye'].append((int(lm.x * w), int(lm.y * h)))

        for idx in MOUTH_INDICES:
            lm = face_landmarks.landmark[idx]
            landmarks_dict['mouth'].append((int(lm.x * w), int(lm.y * h)))

        # Single points
        landmarks_dict['nose'] = (int(face_landmarks.landmark[NOSE_TIP].x * w),
                                  int(face_landmarks.landmark[NOSE_TIP].y * h))
        landmarks_dict['chin'] = (int(face_landmarks.landmark[CHIN].x * w),
                                  int(face_landmarks.landmark[CHIN].y * h))
        landmarks_dict['forehead'] = (int(face_landmarks.landmark[FOREHEAD].x * w),
                                      int(face_landmarks.landmark[FOREHEAD].y * h))

        return landmarks_dict

    def extract_face_roi(self, frame: np.ndarray, landmarks_data: Dict) -> Optional[np.ndarray]:
        """Extract face ROI for emotion classification."""
        if landmarks_data is None:
            return None

        key_points = landmarks_data['key_points']
        all_points = []
        for key in ['left_eye', 'right_eye', 'mouth']:
            all_points.extend(key_points[key])
        all_points.extend([key_points['nose'], key_points['chin'], key_points['forehead']])

        if not all_points:
            return None

        all_points = np.array(all_points)
        x_min, y_min = all_points.min(axis=0)
        x_max, y_max = all_points.max(axis=0)

        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_max = min(frame.shape[0], y_max + padding)

        face_roi = frame[y_min:y_max, x_min:x_max]
        if face_roi.size == 0:
            return None

        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        resized_face = cv2.resize(gray_face, (48, 48))

        return resized_face

    def classify_emotion(self, face_image: np.ndarray) -> Tuple[str, np.ndarray]:
        """Classify emotion from face image with temporal smoothing."""
        if self.model is None or face_image is None:
            probs = np.random.dirichlet(np.ones(7) * 10)
            return self.emotions[probs.argmax()], probs

        normalized = face_image.astype(np.float32) / 255.0
        input_data = np.expand_dims(normalized, axis=[0, -1])  # (1, 48, 48, 1)

        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])[0]

        # Apply temporal smoothing to reduce fluctuations
        self.emotion_probs_history.append(output_data)
        if len(self.emotion_probs_history) > self.smoothing_window:
            self.emotion_probs_history.pop(0)
        
        # Average probabilities over recent frames
        smoothed_probs = np.mean(self.emotion_probs_history, axis=0)
        
        emotion_idx = smoothed_probs.argmax()
        emotion = self.emotions[emotion_idx]

        return emotion, smoothed_probs

    def calculate_visual_confidence(self, landmarks_data: Dict, emotion_probs: np.ndarray) -> float:
        """Calculate visual confidence score with temporal smoothing."""
        if landmarks_data is None:
            return 0.0

        gaze_conf = self._calculate_gaze_confidence(landmarks_data['key_points'])
        pose_conf = self._calculate_pose_confidence(landmarks_data['key_points'])
        emotion_conf = emotion_probs.max()

        weights = [0.3, 0.3, 0.4]
        visual_confidence = np.average([gaze_conf, pose_conf, emotion_conf], weights=weights)

        # Apply exponential moving average for smooth confidence
        self.confidence_history_smooth.append(visual_confidence)
        if len(self.confidence_history_smooth) > self.smoothing_window:
            self.confidence_history_smooth.pop(0)
        
        # Exponential moving average with alpha=0.3
        alpha = 0.3
        smoothed_confidence = self.confidence_history_smooth[0]
        for conf in self.confidence_history_smooth[1:]:
            smoothed_confidence = alpha * conf + (1 - alpha) * smoothed_confidence
        
        return float(smoothed_confidence)

    def _calculate_gaze_confidence(self, key_points: Dict) -> float:
        """Estimate gaze stability confidence."""
        left_eye = np.array(key_points['left_eye'])
        right_eye = np.array(key_points['right_eye'])
        if len(left_eye) == 0 or len(right_eye) == 0:
            return 0.5

        left_center = left_eye.mean(axis=0)
        right_center = right_eye.mean(axis=0)
        self.gaze_history.append([left_center, right_center])
        if len(self.gaze_history) > self.history_length:
            self.gaze_history.pop(0)

        if len(self.gaze_history) < 5:
            return 0.7

        gaze_variance = np.var([g[0][0] for g in self.gaze_history])
        confidence = 1.0 / (1.0 + gaze_variance / 100.0)
        return np.clip(confidence, 0.0, 1.0)

    def _calculate_pose_confidence(self, key_points: Dict) -> float:
        """Estimate head pose stability confidence."""
        nose = np.array(key_points['nose'])
        chin = np.array(key_points['chin'])
        forehead = np.array(key_points['forehead'])
        face_center = (nose + chin + forehead) / 3

        self.pose_history.append(face_center)
        if len(self.pose_history) > self.history_length:
            self.pose_history.pop(0)

        if len(self.pose_history) < 5:
            return 0.7

        pose_variance = np.var(self.pose_history, axis=0).mean()
        confidence = 1.0 / (1.0 + pose_variance / 50.0)
        return np.clip(confidence, 0.0, 1.0)

    def draw_landmarks(self, frame: np.ndarray, landmarks_data: Dict) -> np.ndarray:
        """Draw facial landmarks."""
        if landmarks_data is None:
            return frame

        annotated = frame.copy()
        self.mp_drawing.draw_landmarks(
            image=annotated,
            landmark_list=landmarks_data['landmarks'],
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
        )
        self.mp_drawing.draw_landmarks(
            image=annotated,
            landmark_list=landmarks_data['landmarks'],
            connections=self.mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        return annotated

    def process_frame(self, frame: np.ndarray, draw_landmarks: bool = True) -> Dict:
        """Complete pipeline: detect face, classify emotion, calculate confidence."""
        start_time = time.time()
        landmarks_data = self.detect_face_landmarks(frame)

        if landmarks_data is None:
            return {
                'success': False,
                'emotion': 'none',
                'emotion_probs': np.zeros(7),
                'visual_confidence': 0.0,
                'annotated_frame': frame,
                'latency_ms': (time.time() - start_time) * 1000
            }

        face_roi = self.extract_face_roi(frame, landmarks_data)
        emotion, emotion_probs = self.classify_emotion(face_roi)
        visual_confidence = self.calculate_visual_confidence(landmarks_data, emotion_probs)
        annotated_frame = self.draw_landmarks(frame, landmarks_data) if draw_landmarks else frame
        latency = (time.time() - start_time) * 1000

        return {
            'success': True,
            'emotion': emotion,
            'emotion_probs': emotion_probs,
            'visual_confidence': visual_confidence,
            'annotated_frame': annotated_frame,
            'latency_ms': latency
        }

    def release(self):
        """Release MediaPipe resources."""
        self.face_mesh.close()


# ------------------------
# Example usage (Webcam)
# ------------------------
if __name__ == "__main__":
    detector = VideoEmotionDetector()
    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process_frame(frame, draw_landmarks=True)

        if result['success']:
            annotated = result['annotated_frame']
            emotion = result['emotion']
            confidence = result['visual_confidence']

            cv2.putText(annotated, f"Emotion: {emotion.upper()}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated, f"Confidence: {confidence:.2%}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow('Emotion Detection', annotated)
        else:
            cv2.imshow('Emotion Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()

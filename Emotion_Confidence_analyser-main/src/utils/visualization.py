"""
Visualization Utilities
Functions for plotting and visualizing results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
import cv2

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

class EmotionVisualizer:
    """Visualize emotion detection results."""
    
    @staticmethod
    def plot_emotion_distribution(emotion_counts: Dict[str, int],
                                  save_path: str = None):
        """Plot emotion distribution as bar chart."""
        emotions = list(emotion_counts.keys())
        counts = list(emotion_counts.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(emotions)))
        bars = ax.bar(emotions, counts, color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_xlabel('Emotion', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Emotion Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_emotion_probabilities(probabilities: np.ndarray,
                                   emotion_labels: List[str],
                                   save_path: str = None):
        """Plot emotion probabilities as horizontal bar chart."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        y_pos = np.arange(len(emotion_labels))
        colors = plt.cm.RdYlGn(probabilities)
        
        bars = ax.barh(y_pos, probabilities, color=colors, alpha=0.8, edgecolor='black')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(emotion_labels)
        ax.set_xlabel('Probability', fontsize=12)
        ax.set_title('Emotion Probabilities', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1])
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, prob) in enumerate(zip(bars, probabilities)):
            ax.text(prob + 0.02, i, f'{prob:.2%}',
                   va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray,
                             labels: List[str],
                             save_path: str = None):
        """Plot confusion matrix as heatmap."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'}, ax=ax)
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class ConfidenceVisualizer:
    """Visualize confidence analysis results."""
    
    @staticmethod
    def plot_confidence_over_time(visual_conf: List[float],
                                  audio_conf: List[float],
                                  combined_conf: List[float],
                                  save_path: str = None):
        """Plot confidence scores over time."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        frames = np.arange(len(visual_conf))
        
        ax.plot(frames, visual_conf, label='Visual Confidence', 
               linewidth=2, alpha=0.8, color='#2ecc71')
        ax.plot(frames, audio_conf, label='Audio Confidence',
               linewidth=2, alpha=0.8, color='#3498db')
        ax.plot(frames, combined_conf, label='Combined Confidence',
               linewidth=3, alpha=0.9, color='#e74c3c')
        
        ax.set_xlabel('Frame Number', fontsize=12)
        ax.set_ylabel('Confidence Score', fontsize=12)
        ax.set_title('Confidence Scores Over Time', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.legend(loc='best', fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_confidence_distribution(confidence_scores: List[float],
                                     label: str = "Confidence",
                                     save_path: str = None):
        """Plot distribution of confidence scores."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(confidence_scores, bins=30, alpha=0.7, color='#3498db', edgecolor='black')
        ax1.axvline(np.mean(confidence_scores), color='r', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(confidence_scores):.2f}')
        ax1.set_xlabel('Confidence Score', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'{label} Distribution', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Box plot
        ax2.boxplot(confidence_scores, vert=True, patch_artist=True,
                   boxprops=dict(facecolor='#3498db', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
        ax2.set_ylabel('Confidence Score', fontsize=12)
        ax2.set_title(f'{label} Box Plot', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class PerformanceVisualizer:
    """Visualize performance metrics."""
    
    @staticmethod
    def plot_latency_breakdown(latencies: Dict[str, float],
                              save_path: str = None):
        """Plot latency breakdown as pie chart."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        components = list(latencies.keys())
        times = list(latencies.values())
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
        
        wedges, texts, autotexts = ax.pie(times, labels=components, autopct='%1.1f%%',
                                           colors=colors, startangle=90,
                                           textprops={'fontsize': 11})
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax.set_title('Processing Latency Breakdown', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict: Dict[str, Dict[str, float]],
                               save_path: str = None):
        """Compare metrics across different models/configurations."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = list(metrics_dict.keys())
        metric_names = list(list(metrics_dict.values())[0].keys())
        
        x = np.arange(len(metric_names))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            values = [metrics_dict[model].get(m, 0) for m in metric_names]
            offset = (i - len(models)/2 + 0.5) * width
            ax.bar(x + offset, values, width, label=model, alpha=0.8)
        
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_training_history(history: Dict[str, List[float]],
                             save_path: str = None):
        """Plot training history (loss and accuracy)."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(history.get('loss', [])) + 1)
        
        # Loss plot
        if 'loss' in history:
            ax1.plot(epochs, history['loss'], label='Training Loss', 
                    linewidth=2, marker='o', markersize=4)
        if 'val_loss' in history:
            ax1.plot(epochs, history['val_loss'], label='Validation Loss',
                    linewidth=2, marker='s', markersize=4)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Model Loss', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Accuracy plot
        if 'accuracy' in history:
            ax2.plot(epochs, history['accuracy'], label='Training Accuracy',
                    linewidth=2, marker='o', markersize=4)
        if 'val_accuracy' in history:
            ax2.plot(epochs, history['val_accuracy'], label='Validation Accuracy',
                    linewidth=2, marker='s', markersize=4)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Model Accuracy', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class VideoAnnotator:
    """Annotate video frames with predictions."""
    
    @staticmethod
    def draw_emotion_label(frame: np.ndarray,
                          emotion: str,
                          confidence: float,
                          position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """Draw emotion label on frame."""
        annotated = frame.copy()
        
        text = f"{emotion.upper()}: {confidence:.1%}"
        
        # Choose color based on confidence
        if confidence >= 0.7:
            color = (0, 255, 0)  # Green
        elif confidence >= 0.4:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        # Add background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(annotated, 
                     (position[0] - 5, position[1] - text_height - 5),
                     (position[0] + text_width + 5, position[1] + 5),
                     (0, 0, 0), -1)
        
        # Add text
        cv2.putText(annotated, text, position,
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        return annotated
    
    @staticmethod
    def draw_confidence_bar(frame: np.ndarray,
                           confidence: float,
                           label: str,
                           position: Tuple[int, int],
                           bar_width: int = 200,
                           bar_height: int = 20) -> np.ndarray:
        """Draw confidence bar on frame."""
        annotated = frame.copy()
        x, y = position
        
        # Background
        cv2.rectangle(annotated, (x, y), 
                     (x + bar_width, y + bar_height),
                     (50, 50, 50), -1)
        
        # Filled portion
        fill_width = int(bar_width * confidence)
        
        # Color based on confidence
        if confidence >= 0.7:
            color = (0, 255, 0)
        elif confidence >= 0.4:
            color = (0, 255, 255)
        else:
            color = (0, 0, 255)
        
        cv2.rectangle(annotated, (x, y),
                     (x + fill_width, y + bar_height),
                     color, -1)
        
        # Border
        cv2.rectangle(annotated, (x, y),
                     (x + bar_width, y + bar_height),
                     (255, 255, 255), 2)
        
        # Label
        cv2.putText(annotated, f"{label}: {confidence:.1%}",
                   (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated
    
    @staticmethod
    def create_side_by_side_comparison(frames: List[np.ndarray],
                                       labels: List[str],
                                       save_path: str = None) -> np.ndarray:
        """Create side-by-side comparison of frames."""
        # Ensure all frames have same height
        heights = [f.shape[0] for f in frames]
        target_height = max(heights)
        
        resized_frames = []
        for frame in frames:
            if frame.shape[0] != target_height:
                aspect_ratio = frame.shape[1] / frame.shape[0]
                target_width = int(target_height * aspect_ratio)
                resized = cv2.resize(frame, (target_width, target_height))
            else:
                resized = frame
            resized_frames.append(resized)
        
        # Concatenate horizontally
        combined = np.hstack(resized_frames)
        
        # Add labels
        x_offset = 0
        for i, (frame, label) in enumerate(zip(resized_frames, labels)):
            cv2.putText(combined, label,
                       (x_offset + 10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            x_offset += frame.shape[1]
        
        if save_path:
            cv2.imwrite(save_path, combined)
        
        return combined


def plot_multi_panel_dashboard(emotion_data: Dict,
                               confidence_data: Dict,
                               performance_data: Dict,
                               save_path: str = None):
    """Create comprehensive multi-panel dashboard."""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle('Emotion & Confidence Analysis Dashboard', 
                fontsize=18, fontweight='bold')
    
    # Panel 1: Emotion Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    if 'emotion_counts' in emotion_data:
        emotions = list(emotion_data['emotion_counts'].keys())
        counts = list(emotion_data['emotion_counts'].values())
        ax1.bar(emotions, counts, color='skyblue', alpha=0.7)
        ax1.set_title('Emotion Distribution', fontweight='bold')
        ax1.set_ylabel('Count')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Panel 2: Confidence Over Time
    ax2 = fig.add_subplot(gs[0, 1:])
    if 'visual_conf' in confidence_data:
        frames = range(len(confidence_data['visual_conf']))
        ax2.plot(frames, confidence_data['visual_conf'], label='Visual', alpha=0.7)
        ax2.plot(frames, confidence_data['audio_conf'], label='Audio', alpha=0.7)
        ax2.plot(frames, confidence_data['combined_conf'], label='Combined', linewidth=2)
        ax2.set_title('Confidence Scores Over Time', fontweight='bold')
        ax2.set_ylabel('Confidence')
        ax2.legend()
        ax2.grid(alpha=0.3)
    
    # Panel 3: Performance Metrics
    ax3 = fig.add_subplot(gs[1, 0])
    if 'metrics' in performance_data:
        metrics = performance_data['metrics']
        metric_names = list(metrics.keys())[:5]  # Top 5
        values = [metrics[k] for k in metric_names]
        ax3.barh(metric_names, values, color='lightcoral', alpha=0.7)
        ax3.set_title('Performance Metrics', fontweight='bold')
        ax3.set_xlim([0, 1])
    
    # Panel 4: Latency Breakdown
    ax4 = fig.add_subplot(gs[1, 1])
    if 'latency' in performance_data:
        components = list(performance_data['latency'].keys())
        times = list(performance_data['latency'].values())
        ax4.pie(times, labels=components, autopct='%1.1f%%', startangle=90)
        ax4.set_title('Latency Breakdown', fontweight='bold')
    
    # Panel 5: Confusion Matrix
    ax5 = fig.add_subplot(gs[1:, 2])
    if 'confusion_matrix' in emotion_data:
        cm = emotion_data['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax5, cbar=False)
        ax5.set_title('Confusion Matrix', fontweight='bold')
    
    # Panel 6: Statistics Summary
    ax6 = fig.add_subplot(gs[2, :2])
    ax6.axis('off')
    
    summary_text = []
    if 'total_frames' in performance_data:
        summary_text.append(f"Total Frames: {performance_data['total_frames']}")
    if 'avg_confidence' in confidence_data:
        summary_text.append(f"Avg Confidence: {confidence_data['avg_confidence']:.2%}")
    if 'dominant_emotion' in emotion_data:
        summary_text.append(f"Dominant Emotion: {emotion_data['dominant_emotion']}")
    
    if summary_text:
        ax6.text(0.5, 0.5, '\n'.join(summary_text),
                ha='center', va='center', fontsize=14,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Test emotion visualizer
    print("\n1. Emotion Visualization")
    emotion_counts = {'happy': 45, 'sad': 20, 'angry': 15, 'neutral': 30}
    EmotionVisualizer.plot_emotion_distribution(emotion_counts)
    
    # Test confidence visualizer
    print("\n2. Confidence Visualization")
    visual_conf = np.random.uniform(0.5, 0.9, 100)
    audio_conf = np.random.uniform(0.4, 0.8, 100)
    combined_conf = 0.6 * visual_conf + 0.4 * audio_conf
    ConfidenceVisualizer.plot_confidence_over_time(
        visual_conf.tolist(), audio_conf.tolist(), combined_conf.tolist()
    )
    
    print("\n✓ All visualization tests passed!")
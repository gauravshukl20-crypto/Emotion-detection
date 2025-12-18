"""
Model Evaluation and Performance Testing Scripts
Comprehensive evaluation suite for emotion and confidence models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error, r2_score
)
import time
from pathlib import Path
import json

class EmotionModelEvaluator:
    """Evaluate emotion classification model performance."""
    
    def __init__(self, model, test_data, test_labels):
        """
        Initialize evaluator.
        
        Args:
            model: Trained emotion model
            test_data: Test dataset
            test_labels: True labels
        """
        self.model = model
        self.test_data = test_data
        self.test_labels = test_labels
        self.emotion_labels = ['angry', 'disgusted', 'fearful', 'happy', 
                               'neutral', 'sad', 'surprised']
        self.predictions = None
        self.metrics = {}
    
    def predict(self):
        """Run predictions on test set."""
        print("Running predictions...")
        self.predictions = []
        latencies = []
        
        for i, sample in enumerate(self.test_data):
            start_time = time.time()
            pred = self.model.predict(sample)
            latency = (time.time() - start_time) * 1000
            
            self.predictions.append(pred.argmax())
            latencies.append(latency)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(self.test_data)} samples")
        
        self.predictions = np.array(self.predictions)
        self.metrics['avg_latency_ms'] = np.mean(latencies)
        self.metrics['std_latency_ms'] = np.std(latencies)
        
        print(f"✓ Predictions complete. Avg latency: {self.metrics['avg_latency_ms']:.2f}ms")
    
    def calculate_metrics(self):
        """Calculate classification metrics."""
        if self.predictions is None:
            self.predict()
        
        # Calculate metrics
        self.metrics['accuracy'] = accuracy_score(self.test_labels, self.predictions)
        self.metrics['precision_macro'] = precision_score(self.test_labels, self.predictions, average='macro')
        self.metrics['precision_weighted'] = precision_score(self.test_labels, self.predictions, average='weighted')
        self.metrics['recall_macro'] = recall_score(self.test_labels, self.predictions, average='macro')
        self.metrics['recall_weighted'] = recall_score(self.test_labels, self.predictions, average='weighted')
        self.metrics['f1_macro'] = f1_score(self.test_labels, self.predictions, average='macro')
        self.metrics['f1_weighted'] = f1_score(self.test_labels, self.predictions, average='weighted')
        
        print("\n" + "="*50)
        print("EMOTION MODEL METRICS")
        print("="*50)
        for key, value in self.metrics.items():
            if 'latency' in key:
                print(f"{key}: {value:.2f}")
            else:
                print(f"{key}: {value:.4f}")
        
        return self.metrics
    
    def generate_confusion_matrix(self, save_path: str = None):
        """Generate and plot confusion matrix."""
        if self.predictions is None:
            self.predict()
        
        cm = confusion_matrix(self.test_labels, self.predictions)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.emotion_labels,
                   yticklabels=self.emotion_labels)
        plt.title('Emotion Classification Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to {save_path}")
        
        plt.show()
        
        return cm
    
    def generate_classification_report(self, save_path: str = None):
        """Generate detailed classification report."""
        if self.predictions is None:
            self.predict()
        
        report = classification_report(
            self.test_labels, 
            self.predictions,
            target_names=self.emotion_labels,
            output_dict=True
        )
        
        # Convert to DataFrame
        df_report = pd.DataFrame(report).transpose()
        
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(df_report)
        
        if save_path:
            df_report.to_csv(save_path)
            print(f"✓ Report saved to {save_path}")
        
        return df_report
    
    def plot_per_class_performance(self, save_path: str = None):
        """Plot per-class precision, recall, and F1-score."""
        if self.predictions is None:
            self.predict()
        
        # Calculate per-class metrics
        precision = precision_score(self.test_labels, self.predictions, average=None)
        recall = recall_score(self.test_labels, self.predictions, average=None)
        f1 = f1_score(self.test_labels, self.predictions, average=None)
        
        # Plot
        x = np.arange(len(self.emotion_labels))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Emotion', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.emotion_labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Per-class performance plot saved to {save_path}")
        
        plt.show()


class AudioModelEvaluator:
    """Evaluate audio confidence model performance."""
    
    def __init__(self, model, test_features, test_labels):
        """
        Initialize evaluator.
        
        Args:
            model: Trained audio confidence model
            test_features: Test feature vectors
            test_labels: True confidence scores
        """
        self.model = model
        self.test_features = test_features
        self.test_labels = test_labels
        self.predictions = None
        self.metrics = {}
    
    def predict(self):
        """Run predictions on test set."""
        print("Running audio predictions...")
        latencies = []
        
        self.predictions = []
        for i, features in enumerate(self.test_features):
            start_time = time.time()
            pred = self.model.predict([features])[0]
            latency = (time.time() - start_time) * 1000
            
            self.predictions.append(pred)
            latencies.append(latency)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(self.test_features)} samples")
        
        self.predictions = np.array(self.predictions)
        self.metrics['avg_latency_ms'] = np.mean(latencies)
        self.metrics['std_latency_ms'] = np.std(latencies)
        
        print(f"✓ Predictions complete. Avg latency: {self.metrics['avg_latency_ms']:.2f}ms")
    
    def calculate_metrics(self):
        """Calculate regression metrics."""
        if self.predictions is None:
            self.predict()
        
        # Calculate metrics
        self.metrics['mae'] = mean_absolute_error(self.test_labels, self.predictions)
        self.metrics['rmse'] = np.sqrt(np.mean((self.test_labels - self.predictions) ** 2))
        self.metrics['r2'] = r2_score(self.test_labels, self.predictions)
        self.metrics['mean_error'] = np.mean(self.test_labels - self.predictions)
        self.metrics['std_error'] = np.std(self.test_labels - self.predictions)
        
        # Accuracy within thresholds
        self.metrics['accuracy_0.1'] = np.mean(np.abs(self.test_labels - self.predictions) < 0.1)
        self.metrics['accuracy_0.2'] = np.mean(np.abs(self.test_labels - self.predictions) < 0.2)
        
        print("\n" + "="*50)
        print("AUDIO CONFIDENCE MODEL METRICS")
        print("="*50)
        for key, value in self.metrics.items():
            print(f"{key}: {value:.4f}")
        
        return self.metrics
    
    def plot_predictions_vs_actual(self, save_path: str = None):
        """Plot predicted vs actual confidence scores."""
        if self.predictions is None:
            self.predict()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        ax1.scatter(self.test_labels, self.predictions, alpha=0.5, s=20)
        ax1.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Prediction')
        ax1.set_xlabel('True Confidence', fontsize=12)
        ax1.set_ylabel('Predicted Confidence', fontsize=12)
        ax1.set_title('Predicted vs Actual Confidence', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])
        
        # Error distribution
        errors = self.test_labels - self.predictions
        ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
        ax2.set_xlabel('Prediction Error', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Error Distribution', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Prediction plot saved to {save_path}")
        
        plt.show()
    
    def plot_error_analysis(self, save_path: str = None):
        """Analyze errors by confidence level."""
        if self.predictions is None:
            self.predict()
        
        errors = np.abs(self.test_labels - self.predictions)
        
        # Bin by true confidence level
        bins = np.linspace(0, 1, 11)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_errors = []
        
        for i in range(len(bins) - 1):
            mask = (self.test_labels >= bins[i]) & (self.test_labels < bins[i+1])
            if mask.sum() > 0:
                bin_errors.append(errors[mask].mean())
            else:
                bin_errors.append(0)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(bin_centers, bin_errors, width=0.08, alpha=0.7, edgecolor='black')
        ax.set_xlabel('True Confidence Level', fontsize=12)
        ax.set_ylabel('Mean Absolute Error', fontsize=12)
        ax.set_title('Error Analysis by Confidence Level', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Error analysis plot saved to {save_path}")
        
        plt.show()


class LatencyBenchmark:
    """Benchmark system latency and performance."""
    
    def __init__(self, combined_inference):
        """
        Initialize benchmark.
        
        Args:
            combined_inference: CombinedInference instance
        """
        self.combined_inference = combined_inference
        self.results = {
            'video': [],
            'audio': [],
            'combined': [],
            'total': []
        }
    
    def benchmark_video(self, test_frames, iterations: int = 100):
        """Benchmark video processing."""
        print(f"\nBenchmarking video processing ({iterations} iterations)...")
        
        latencies = []
        for i in range(iterations):
            frame = test_frames[i % len(test_frames)]
            
            start_time = time.time()
            result = self.combined_inference.video_detector.process_frame(frame, draw_landmarks=False)
            latency = (time.time() - start_time) * 1000
            
            latencies.append(latency)
        
        self.results['video'] = latencies
        
        print(f"✓ Video processing:")
        print(f"  Mean: {np.mean(latencies):.2f}ms")
        print(f"  Std: {np.std(latencies):.2f}ms")
        print(f"  Min: {np.min(latencies):.2f}ms")
        print(f"  Max: {np.max(latencies):.2f}ms")
        print(f"  p95: {np.percentile(latencies, 95):.2f}ms")
        
        return latencies
    
    def benchmark_audio(self, test_audio_chunks, iterations: int = 100):
        """Benchmark audio processing."""
        print(f"\nBenchmarking audio processing ({iterations} iterations)...")
        
        latencies = []
        for i in range(iterations):
            audio = test_audio_chunks[i % len(test_audio_chunks)]
            
            start_time = time.time()
            result = self.combined_inference.audio_detector.process_audio_chunk(audio)
            latency = (time.time() - start_time) * 1000
            
            latencies.append(latency)
        
        self.results['audio'] = latencies
        
        print(f"✓ Audio processing:")
        print(f"  Mean: {np.mean(latencies):.2f}ms")
        print(f"  Std: {np.std(latencies):.2f}ms")
        print(f"  Min: {np.min(latencies):.2f}ms")
        print(f"  Max: {np.max(latencies):.2f}ms")
        print(f"  p95: {np.percentile(latencies, 95):.2f}ms")
        
        return latencies
    
    def benchmark_combined(self, test_frames, test_audio_chunks, iterations: int = 100):
        """Benchmark combined processing."""
        print(f"\nBenchmarking combined processing ({iterations} iterations)...")
        
        latencies = []
        for i in range(iterations):
            frame = test_frames[i % len(test_frames)]
            audio = test_audio_chunks[i % len(test_audio_chunks)]
            
            start_time = time.time()
            result = self.combined_inference.process_frame_with_audio(
                frame, audio, draw_overlays=False, apply_smoothing=False
            )
            latency = (time.time() - start_time) * 1000
            
            latencies.append(latency)
        
        self.results['total'] = latencies
        
        print(f"✓ Combined processing:")
        print(f"  Mean: {np.mean(latencies):.2f}ms")
        print(f"  Std: {np.std(latencies):.2f}ms")
        print(f"  Min: {np.min(latencies):.2f}ms")
        print(f"  Max: {np.max(latencies):.2f}ms")
        print(f"  p95: {np.percentile(latencies, 95):.2f}ms")
        print(f"  FPS: {1000.0 / np.mean(latencies):.2f}")
        
        return latencies
    
    def plot_latency_distribution(self, save_path: str = None):
        """Plot latency distributions."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        components = [
            ('video', 'Video Processing', axes[0, 0]),
            ('audio', 'Audio Processing', axes[0, 1]),
            ('total', 'Combined Processing', axes[1, 0])
        ]
        
        for key, title, ax in components:
            if key in self.results and len(self.results[key]) > 0:
                latencies = self.results[key]
                
                ax.hist(latencies, bins=30, alpha=0.7, edgecolor='black')
                ax.axvline(np.mean(latencies), color='r', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(latencies):.1f}ms')
                ax.axvline(np.percentile(latencies, 95), color='orange', 
                          linestyle='--', linewidth=2, label=f'p95: {np.percentile(latencies, 95):.1f}ms')
                ax.set_xlabel('Latency (ms)', fontsize=11)
                ax.set_ylabel('Frequency', fontsize=11)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(alpha=0.3)
        
        # Summary table
        ax = axes[1, 1]
        ax.axis('off')
        
        summary_data = []
        for key in ['video', 'audio', 'total']:
            if key in self.results and len(self.results[key]) > 0:
                latencies = self.results[key]
                summary_data.append([
                    key.capitalize(),
                    f"{np.mean(latencies):.1f}",
                    f"{np.std(latencies):.1f}",
                    f"{np.percentile(latencies, 95):.1f}"
                ])
        
        table = ax.table(cellText=summary_data,
                        colLabels=['Component', 'Mean (ms)', 'Std (ms)', 'p95 (ms)'],
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0.3, 1, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(4):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.suptitle('Latency Benchmark Results', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Latency plot saved to {save_path}")
        
        plt.show()
    
    def export_results(self, output_path: str):
        """Export benchmark results to CSV."""
        data = []
        for component, latencies in self.results.items():
            if len(latencies) > 0:
                for lat in latencies:
                    data.append({'component': component, 'latency_ms': lat})
        
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)
        print(f"✓ Benchmark results exported to {output_path}")


# Example usage
if __name__ == "__main__":
    print("="*60)
    print("MODEL EVALUATION AND BENCHMARKING")
    print("="*60)
    
    # Example: Emotion model evaluation
    print("\n1. EMOTION MODEL EVALUATION")
    print("-" * 60)
    
    # Generate dummy test data
    test_data = np.random.randn(500, 48, 48, 1)
    test_labels = np.random.randint(0, 7, 500)
    
    # Note: Replace with actual model
    class DummyEmotionModel:
        def predict(self, x):
            return np.random.randn(1, 7)
    
    emotion_eval = EmotionModelEvaluator(
        model=DummyEmotionModel(),
        test_data=test_data,
        test_labels=test_labels
    )
    
    emotion_metrics = emotion_eval.calculate_metrics()
    emotion_eval.generate_confusion_matrix('docs/confusion_matrix.png')
    emotion_eval.generate_classification_report('docs/classification_report.csv')
    
    print("\n2. AUDIO MODEL EVALUATION")
    print("-" * 60)
    
    # Generate dummy audio test data
    test_features = np.random.randn(300, 50)
    test_conf_labels = np.random.uniform(0, 1, 300)
    
    class DummyAudioModel:
        def predict(self, x):
            return np.random.uniform(0, 1, len(x))
    
    audio_eval = AudioModelEvaluator(
        model=DummyAudioModel(),
        test_features=test_features,
        test_labels=test_conf_labels
    )
    
    audio_metrics = audio_eval.calculate_metrics()
    audio_eval.plot_predictions_vs_actual('docs/audio_predictions.png')
    
    print("\n3. LATENCY BENCHMARKING")
    print("-" * 60)
    
    # Note: Use actual combined inference system
    print("Latency benchmarking requires actual model instances.")
    print("See benchmark_latency.py for complete implementation.")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
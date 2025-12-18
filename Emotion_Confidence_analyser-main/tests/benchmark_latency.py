"""
Benchmark System Latency
Comprehensive performance benchmarking for all components
"""
import sys
from pathlib import Path

# Add src directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'tests'))

import sys
sys.path.append('src')

import numpy as np
import cv2
import time
import pandas as pd
from pathlib import Path

from video_emotion import VideoEmotionDetector
from audio_confidence import AudioConfidenceDetector
from combined_inference import CombinedInference
from utils.visualization import PerformanceVisualizer

def generate_test_frames(count=100, size=(640, 480)):
    """Generate synthetic test frames."""
    print(f"Generating {count} test frames...")
    frames = []
    for i in range(count):
        # Generate random frame with face-like pattern
        frame = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        frames.append(frame)
    print(f"✓ Generated {count} frames")
    return frames


def generate_test_audio(count=100, duration=2.0, sr=22050):
    """Generate synthetic audio chunks."""
    print(f"Generating {count} test audio chunks...")
    chunks = []
    samples = int(duration * sr)
    for i in range(count):
        audio = np.random.randn(samples).astype(np.float32)
        chunks.append(audio)
    print(f"✓ Generated {count} audio chunks")
    return chunks


def benchmark_component(name, func, test_data, iterations=100, warmup=10):
    """
    Benchmark a single component.
    
    Args:
        name: Component name
        func: Function to benchmark
        test_data: Test data list
        iterations: Number of iterations
        warmup: Warmup iterations
        
    Returns:
        Dictionary of latency statistics
    """
    print(f"\nBenchmarking {name}...")
    
    # Warmup
    print(f"  Running {warmup} warmup iterations...")
    for i in range(warmup):
        func(test_data[i % len(test_data)])
    
    # Actual benchmark
    print(f"  Running {iterations} benchmark iterations...")
    latencies = []
    
    for i in range(iterations):
        data = test_data[i % len(test_data)]
        
        start_time = time.time()
        func(data)
        latency = (time.time() - start_time) * 1000
        
        latencies.append(latency)
        
        if (i + 1) % 25 == 0:
            print(f"    Progress: {i+1}/{iterations}")
    
    latencies = np.array(latencies)
    
    stats = {
        'mean': np.mean(latencies),
        'std': np.std(latencies),
        'min': np.min(latencies),
        'max': np.max(latencies),
        'median': np.median(latencies),
        'p95': np.percentile(latencies, 95),
        'p99': np.percentile(latencies, 99)
    }
    
    print(f"  ✓ {name} benchmark complete")
    print(f"    Mean: {stats['mean']:.2f}ms, Std: {stats['std']:.2f}ms")
    print(f"    Min: {stats['min']:.2f}ms, Max: {stats['max']:.2f}ms")
    print(f"    p95: {stats['p95']:.2f}ms, p99: {stats['p99']:.2f}ms")
    
    return stats, latencies


def main():
    print("="*70)
    print("SYSTEM LATENCY BENCHMARK")
    print("="*70)
    
    # Configuration
    iterations = 100
    warmup = 10
    
    # Initialize components
    print("\n1. Initializing components...")
    video_detector = VideoEmotionDetector()
    audio_detector = AudioConfidenceDetector()
    combined_inference = CombinedInference(video_detector, audio_detector)
    
    print("   ✓ All components initialized")
    
    # Generate test data
    print("\n2. Generating test data...")
    test_frames = generate_test_frames(count=iterations)
    test_audio = generate_test_audio(count=iterations)
    
    # Benchmark video processing
    print("\n3. Benchmarking video processing...")
    
    def video_func(frame):
        return video_detector.process_frame(frame, draw_landmarks=False)
    
    video_stats, video_latencies = benchmark_component(
        "Video Emotion Detection",
        video_func,
        test_frames,
        iterations,
        warmup
    )
    
    # Benchmark audio processing
    print("\n4. Benchmarking audio processing...")
    
    def audio_func(audio):
        return audio_detector.process_audio_chunk(audio)
    
    audio_stats, audio_latencies = benchmark_component(
        "Audio Confidence Analysis",
        audio_func,
        test_audio,
        iterations,
        warmup
    )
    
    # Benchmark combined processing
    print("\n5. Benchmarking combined processing...")
    
    def combined_func(data):
        frame, audio = data
        return combined_inference.process_frame_with_audio(
            frame, audio, draw_overlays=False, apply_smoothing=False
        )
    
    combined_data = list(zip(test_frames, test_audio))
    combined_stats, combined_latencies = benchmark_component(
        "Combined Multi-modal Processing",
        combined_func,
        combined_data,
        iterations,
        warmup
    )
    
    # Calculate throughput
    print("\n6. Calculating throughput metrics...")
    
    throughput = {
        'video_fps': 1000 / video_stats['mean'],
        'audio_fps': 1000 / audio_stats['mean'],
        'combined_fps': 1000 / combined_stats['mean']
    }
    
    print(f"   Video FPS:    {throughput['video_fps']:.2f}")
    print(f"   Audio FPS:    {throughput['audio_fps']:.2f}")
    print(f"   Combined FPS: {throughput['combined_fps']:.2f}")
    
    # Compile results
    print("\n7. Compiling results...")
    
    results = {
        'video': video_stats,
        'audio': audio_stats,
        'combined': combined_stats
    }
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*70)
    
    print("\n📊 Component Latencies:")
    print(f"\n  Video Emotion Detection:")
    print(f"    Mean:   {video_stats['mean']:6.2f}ms")
    print(f"    p95:    {video_stats['p95']:6.2f}ms")
    print(f"    Std:    {video_stats['std']:6.2f}ms")
    
    print(f"\n  Audio Confidence Analysis:")
    print(f"    Mean:   {audio_stats['mean']:6.2f}ms")
    print(f"    p95:    {audio_stats['p95']:6.2f}ms")
    print(f"    Std:    {audio_stats['std']:6.2f}ms")
    
    print(f"\n  Combined Processing:")
    print(f"    Mean:   {combined_stats['mean']:6.2f}ms")
    print(f"    p95:    {combined_stats['p95']:6.2f}ms")
    print(f"    Std:    {combined_stats['std']:6.2f}ms")
    
    print(f"\n⚡ Throughput:")
    print(f"    Video:    {throughput['video_fps']:5.2f} FPS")
    print(f"    Audio:    {throughput['audio_fps']:5.2f} FPS")
    print(f"    Combined: {throughput['combined_fps']:5.2f} FPS")
    
    # Performance targets
    print(f"\n🎯 Performance Targets:")
    targets = {
        'Video < 100ms': video_stats['mean'] < 100,
        'Audio < 50ms': audio_stats['mean'] < 50,
        'Combined < 150ms': combined_stats['mean'] < 150,
        'Combined FPS > 8': throughput['combined_fps'] > 8,
        'p95 < 200ms': combined_stats['p95'] < 200
    }
    
    for target, achieved in targets.items():
        status = "✓" if achieved else "✗"
        print(f"    {status} {target}")
    
    all_achieved = all(targets.values())
    
    if all_achieved:
        print("\n🎉 All performance targets achieved!")
    else:
        print("\n⚠️  Some targets not met. Consider optimization.")
    
    # Generate visualizations
    print("\n8. Generating visualizations...")
    
    import matplotlib.pyplot as plt
    
    # Latency distribution comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Video latency histogram
    axes[0, 0].hist(video_latencies, bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].axvline(video_stats['mean'], color='r', linestyle='--', linewidth=2, 
                       label=f"Mean: {video_stats['mean']:.1f}ms")
    axes[0, 0].set_xlabel('Latency (ms)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Video Processing Latency', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Audio latency histogram
    axes[0, 1].hist(audio_latencies, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].axvline(audio_stats['mean'], color='r', linestyle='--', linewidth=2,
                       label=f"Mean: {audio_stats['mean']:.1f}ms")
    axes[0, 1].set_xlabel('Latency (ms)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Audio Processing Latency', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Combined latency histogram
    axes[1, 0].hist(combined_latencies, bins=30, alpha=0.7, color='purple', edgecolor='black')
    axes[1, 0].axvline(combined_stats['mean'], color='r', linestyle='--', linewidth=2,
                       label=f"Mean: {combined_stats['mean']:.1f}ms")
    axes[1, 0].set_xlabel('Latency (ms)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Combined Processing Latency', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Comparison bar chart
    components = ['Video', 'Audio', 'Combined']
    means = [video_stats['mean'], audio_stats['mean'], combined_stats['mean']]
    p95s = [video_stats['p95'], audio_stats['p95'], combined_stats['p95']]
    
    x = np.arange(len(components))
    width = 0.35
    
    axes[1, 1].bar(x - width/2, means, width, label='Mean', alpha=0.8)
    axes[1, 1].bar(x + width/2, p95s, width, label='p95', alpha=0.8)
    axes[1, 1].set_ylabel('Latency (ms)')
    axes[1, 1].set_title('Component Latency Comparison', fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(components)
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Latency Benchmark Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('docs/latency_benchmark_results.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved docs/latency_benchmark_results.png")
    plt.close()
    
    # Save detailed results
    print("\n9. Saving detailed results...")
    
    # Create DataFrame
    results_df = pd.DataFrame({
        'component': ['Video', 'Audio', 'Combined'],
        'mean_ms': [video_stats['mean'], audio_stats['mean'], combined_stats['mean']],
        'std_ms': [video_stats['std'], audio_stats['std'], combined_stats['std']],
        'min_ms': [video_stats['min'], audio_stats['min'], combined_stats['min']],
        'max_ms': [video_stats['max'], audio_stats['max'], combined_stats['max']],
        'median_ms': [video_stats['median'], audio_stats['median'], combined_stats['median']],
        'p95_ms': [video_stats['p95'], audio_stats['p95'], combined_stats['p95']],
        'p99_ms': [video_stats['p99'], audio_stats['p99'], combined_stats['p99']],
        'fps': [throughput['video_fps'], throughput['audio_fps'], throughput['combined_fps']]
    })
    
    results_df.to_csv('docs/latency_benchmark_summary.csv', index=False)
    print("   ✓ Saved docs/latency_benchmark_summary.csv")
    
    # Save raw latencies
    raw_data = pd.DataFrame({
        'video_ms': video_latencies,
        'audio_ms': audio_latencies,
        'combined_ms': combined_latencies
    })
    raw_data.to_csv('docs/latency_benchmark_raw.csv', index=False)
    print("   ✓ Saved docs/latency_benchmark_raw.csv")
    
    print("\n" + "="*70)
    print("✓ Latency benchmark complete!")
    print("="*70)
    
    return results


if __name__ == "__main__":
    main()
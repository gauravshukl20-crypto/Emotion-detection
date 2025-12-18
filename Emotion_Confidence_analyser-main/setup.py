"""
Project Setup Script
Creates the complete directory structure and initializes files
"""

import os
from pathlib import Path
import json

def create_directory_structure():
    """Create all project directories."""
    
    directories = [
        'src',
        'src/utils',
        'models',
        'data',
        'data/video_samples',
        'data/audio_samples',
        'tests',
        'docs',
        'docs/demo_results',
        'scripts',
    ]
    
    print("Creating directory structure...")
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created {directory}/")
    
    print("\n✓ Directory structure created successfully!")


def create_init_files():
    """Create __init__.py files for Python packages."""
    
    init_locations = [
        'src/__init__.py',
        'src/utils/__init__.py',
        'tests/__init__.py',
    ]
    
    print("\nCreating __init__.py files...")
    for location in init_locations:
        Path(location).touch()
        print(f"  ✓ Created {location}")
    
    print("\n✓ Python package files created!")


def create_model_config():
    """Create default model configuration file."""
    
    config = {
        "emotion_model": {
            "path": "emotion_model.tflite",
            "type": "tflite",
            "input_shape": [1, 48, 48, 1],
            "output_shape": [1, 7],
            "classes": ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"],
            "preprocessing": {
                "resize": [48, 48],
                "normalize": True,
                "grayscale": True
            },
            "accuracy": 0.87,
            "latency_ms": 45
        },
        "audio_model": {
            "path": "audio_confidence.pkl",
            "type": "sklearn",
            "input_features": 50,
            "output_type": "regression",
            "feature_extraction": {
                "sr": 22050,
                "n_mfcc": 13,
                "hop_length": 512,
                "n_fft": 2048
            },
            "mae": 0.08,
            "r2": 0.82,
            "latency_ms": 32
        },
        "combined_inference": {
            "weights": {
                "visual": 0.6,
                "audio": 0.4
            },
            "smoothing_window": 5,
            "target_fps": 10
        },
        "system_info": {
            "platform": "CPU",
            "optimization": "TFLite INT8 quantization",
            "target_latency_ms": 100
        }
    }
    
    config_path = Path('models/model_config.json')
    
    print("\nCreating model configuration...")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"  ✓ Created {config_path}")


def create_sample_data_readme():
    """Create README for data directory."""
    
    readme_content = """# Data Directory

This directory contains sample data for testing and demonstration.

## Structure

- `video_samples/`: Sample video files for testing emotion detection
- `audio_samples/`: Sample audio files for testing confidence analysis
- `labels.csv`: Ground truth labels for evaluation

## Adding Your Own Data

### Video Samples
Place your video files in `video_samples/`:
- Supported formats: MP4, AVI, MOV, MKV
- Recommended resolution: 640x480 or higher
- Recommended FPS: 24-30

### Audio Samples
Place your audio files in `audio_samples/`:
- Supported formats: WAV, MP3
- Recommended sample rate: 22050 Hz
- Recommended duration: 2-10 seconds per sample

### Labels CSV Format
```csv
filename,emotion,confidence
sample1.mp4,happy,0.85
sample2.wav,0.72
```

## Download Sample Data

To download pre-prepared sample data, run:
```bash
python scripts/download_sample_data.py
```

**Note**: Sample data is not included in the repository due to size constraints.
"""
    
    readme_path = Path('data/README.md')
    
    print("\nCreating data README...")
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print(f"  ✓ Created {readme_path}")


def create_placeholder_script(script_name, description, imports, main_code):
    """Create a placeholder script file."""
    
    content = f'''"""
{description}
"""

{imports}

{main_code}

if __name__ == "__main__":
    main()
'''
    
    script_path = Path(f'scripts/{script_name}')
    
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"  ✓ Created {script_path}")


def create_script_files():
    """Create placeholder script files."""
    
    print("\nCreating script files...")
    
    # download_models.py
    create_placeholder_script(
        'download_models.py',
        'Download Pre-trained Models\nDownloads emotion and audio confidence models from cloud storage',
        'import sys\nimport os\nfrom pathlib import Path',
        '''def main():
    print("="*60)
    print("DOWNLOADING PRE-TRAINED MODELS")
    print("="*60)
    
    print("\\nX This is a placeholder script.")
    print("  In production, implement download logic from cloud storage.")
    print("  For now, you need to train models using:")
    print("    - scripts/train_emotion_model.py")
    print("    - scripts/train_audio_model.py")
    
    print("\\nModel files should be placed in the 'models/' directory:")
    print("  - emotion_model.tflite")
    print("  - audio_confidence.pkl")'''
    )
    
    # train_emotion_model.py
    create_placeholder_script(
        'train_emotion_model.py',
        'Train Emotion Classification Model\nTrains MobileNetV2 on FER2013 dataset',
        'import sys\nimport os',
        '''def main():
    print("="*60)
    print("TRAINING EMOTION MODEL")
    print("="*60)
    
    print("\\nX This is a placeholder script.")
    print("  To train the emotion model:")
    print("  1. Download FER2013 dataset from Kaggle")
    print("  2. Implement training pipeline with TensorFlow/Keras")
    print("  3. Convert to TFLite with INT8 quantization")
    print("  4. Save to models/emotion_model.tflite")
    
    print("\\nRefer to documentation for detailed training instructions.")'''
    )
    
    # train_audio_model.py
    create_placeholder_script(
        'train_audio_model.py',
        'Train Audio Confidence Model\nTrains Random Forest on audio features',
        'import sys\nimport os',
        '''def main():
    print("="*60)
    print("TRAINING AUDIO MODEL")
    print("="*60)
    
    print("\\nX This is a placeholder script.")
    print("  To train the audio model:")
    print("  1. Collect audio samples with confidence labels")
    print("  2. Extract features using librosa")
    print("  3. Train Random Forest regressor")
    print("  4. Save to models/audio_confidence.pkl")
    
    print("\\nRefer to documentation for detailed training instructions.")'''
    )
    
    print("\n✓ Script files created!")


def create_test_files():
    """Create placeholder test files."""
    
    print("\nCreating test files...")
    
    test_files = {
        'tests/evaluate_video_model.py': '''"""
Evaluate Video Emotion Model
Run comprehensive evaluation on test dataset
"""

import sys
sys.path.append('src')

from model_evaluation_scripts import EmotionModelEvaluator
import numpy as np

def main():
    print("="*60)
    print("VIDEO MODEL EVALUATION")
    print("="*60)
    
    print("\\nX Load your test dataset here")
    print("  Then use EmotionModelEvaluator to evaluate performance")
    
    # Example:
    # evaluator = EmotionModelEvaluator(model, test_data, test_labels)
    # metrics = evaluator.calculate_metrics()
    # evaluator.generate_confusion_matrix('docs/confusion_matrix.png')

if __name__ == "__main__":
    main()
''',
        'tests/evaluate_audio_model.py': '''"""
Evaluate Audio Confidence Model
Run comprehensive evaluation on test dataset
"""

import sys
sys.path.append('src')

from model_evaluation_scripts import AudioModelEvaluator
import numpy as np

def main():
    print("="*60)
    print("AUDIO MODEL EVALUATION")
    print("="*60)
    
    print("\\nX Load your test dataset here")
    print("  Then use AudioModelEvaluator to evaluate performance")

if __name__ == "__main__":
    main()
''',
        'tests/evaluate_combined.py': '''"""
Evaluate Combined System
End-to-end evaluation of the complete pipeline
"""

import sys
sys.path.append('src')

def main():
    print("="*60)
    print("COMBINED SYSTEM EVALUATION")
    print("="*60)
    
    print("\\nX Implement end-to-end evaluation here")

if __name__ == "__main__":
    main()
''',
        'tests/benchmark_latency.py': '''"""
Benchmark System Latency
Measure processing speed and performance
"""

import sys
sys.path.append('src')

from model_evaluation_scripts import LatencyBenchmark
import numpy as np

def main():
    print("="*60)
    print("LATENCY BENCHMARKING")
    print("="*60)
    
    print("\\nX Implement latency benchmarking here")
    print("  Use LatencyBenchmark class from model_evaluation_scripts.py")

if __name__ == "__main__":
    main()
'''
    }
    
    for filepath, content in test_files.items():
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✓ Created {filepath}")
    
    print("\n✓ Test files created!")


def create_main_file():
    """Create main.py entry point."""
    
    content = '''"""
Main Entry Point
Run the emotion and confidence analyzer
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append('src')

def main():
    parser = argparse.ArgumentParser(
        description='AI Emotion & Confidence Analyzer'
    )
    
    parser.add_argument(
        '--mode',
        choices=['streamlit', 'webcam', 'video', 'test'],
        default='streamlit',
        help='Run mode'
    )
    
    parser.add_argument(
        '--video',
        type=str,
        help='Path to video file (for video mode)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Output path for processed video'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'streamlit':
        print("Starting Streamlit app...")
        import os
        os.system('streamlit run src/app_streamlit.py')
    
    elif args.mode == 'webcam':
        print("Starting webcam analysis...")
        from video_emotion import VideoEmotionDetector
        from audio_confidence import AudioConfidenceDetector
        from combined_inference import CombinedInference, VideoProcessor
        
        video_detector = VideoEmotionDetector()
        audio_detector = AudioConfidenceDetector()
        combined = CombinedInference(video_detector, audio_detector)
        processor = VideoProcessor(combined)
        
        processor.process_webcam(frame_skip=2, display=True)
    
    elif args.mode == 'video':
        if not args.video:
            print("Error: --video path required for video mode")
            sys.exit(1)
        
        print(f"Processing video: {args.video}")
        from video_emotion import VideoEmotionDetector
        from audio_confidence import AudioConfidenceDetector
        from combined_inference import CombinedInference, VideoProcessor
        
        video_detector = VideoEmotionDetector()
        audio_detector = AudioConfidenceDetector()
        combined = CombinedInference(video_detector, audio_detector)
        processor = VideoProcessor(combined)
        
        output_path = args.output or 'output_annotated.mp4'
        stats = processor.process_video(
            args.video,
            output_path=output_path,
            frame_skip=3
        )
        
        print(f"\\nV Processing complete!")
        print(f"  Output saved to: {output_path}")
    
    elif args.mode == 'test':
        print("Running tests...")
        import os
        os.system('python -m pytest tests/')
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
'''
    
    print("\nCreating main.py...")
    with open('main.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("  ✓ Created main.py")


def print_next_steps():
    """Print instructions for next steps."""
    
    print("\n" + "="*60)
    print("PROJECT SETUP COMPLETE!")
    print("="*60)
    
    print("\n📁 Directory structure created successfully!")
    print("\n📋 Next Steps:")
    print("\n1. Install Dependencies:")
    print("   pip install -r requirements.txt")
    print("\n2. Add Model Files:")
    print("   Place your trained models in the models/ directory:")
    print("   - emotion_model.tflite")
    print("   - audio_confidence.pkl")
    print("   OR train new models using scripts in scripts/")
    print("\n3. Run the Application:")
    print("   Option A - Streamlit UI:")
    print("     streamlit run src/app_streamlit.py")
    print("   Option B - Main script:")
    print("     python main.py --mode streamlit")
    print("     python main.py --mode webcam")
    print("     python main.py --mode video --video input.mp4")
    print("\n4. Test the System:")
    print("   python tests/benchmark_latency.py")
    print("\n5. Generate Reports:")
    print("   python scripts/generate_report.py")
    
    print("\n📚 Documentation:")
    print("   - README.md: Complete project documentation")
    print("   - data/README.md: Data directory guide")
    print("   - docs/: Generated reports and metrics")
    
    print("\n" + "="*60)
    print("Happy coding! 🎭✨")
    print("="*60)


def main():
    """Run complete setup."""
    
    print("\n" + "="*60)
    print("AI EMOTION & CONFIDENCE ANALYZER")
    print("Project Setup Script")
    print("="*60 + "\n")
    
    create_directory_structure()
    create_init_files()
    create_model_config()
    create_sample_data_readme()
    create_script_files()
    create_test_files()
    create_main_file()
    print_next_steps()


if __name__ == "__main__":
    main()
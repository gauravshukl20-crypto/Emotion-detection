"""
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
        
        print(f"\nV Processing complete!")
        print(f"  Output saved to: {output_path}")
    
    elif args.mode == 'test':
        print("Running tests...")
        import os
        os.system('python -m pytest tests/')
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

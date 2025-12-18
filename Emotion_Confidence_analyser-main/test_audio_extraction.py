"""
Test the multi-method audio extraction from video
"""
import sys
sys.path.insert(0, 'src')

from src.audio_confidence import AudioConfidenceDetector, FFMPEG_AVAILABLE, OPENCV_AVAILABLE, MOVIEPY_AVAILABLE

print("=" * 70)
print("AUDIO EXTRACTION CAPABILITIES CHECK")
print("=" * 70)

print(f"\n✓ Available extraction methods:")
print(f"  FFmpeg:  {'✓ AVAILABLE' if FFMPEG_AVAILABLE else '✗ Not installed'}")
print(f"  OpenCV:  {'✓ AVAILABLE' if OPENCV_AVAILABLE else '✗ Not installed'}")
print(f"  MoviePy: {'✓ AVAILABLE' if MOVIEPY_AVAILABLE else '✗ Not installed'}")

if not any([FFMPEG_AVAILABLE, OPENCV_AVAILABLE, MOVIEPY_AVAILABLE]):
    print("\n⚠️  WARNING: No audio extraction methods available!")
    print("\nRecommended installation (choose one):")
    print("\n1. FFmpeg (BEST - fastest):")
    print("   choco install ffmpeg")
    print("   OR download from: https://www.gyan.dev/ffmpeg/builds/")
    print("\n2. MoviePy (EASY - slower):")
    print("   pip install moviepy")
    print("\n3. OpenCV (if you need video processing):")
    print("   pip install opencv-python")
else:
    print("\n✓ Audio extraction is supported!")
    if FFMPEG_AVAILABLE:
        print("  Using FFmpeg (fastest method)")
    elif OPENCV_AVAILABLE:
        print("  Using OpenCV fallback")
    elif MOVIEPY_AVAILABLE:
        print("  Using MoviePy fallback (slower)")

print("\n" + "=" * 70)

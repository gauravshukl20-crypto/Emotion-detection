"""
Comprehensive test showing audio extraction priority and capabilities
"""
import sys
sys.path.insert(0, 'src')

from src.audio_confidence import AudioConfidenceDetector, FFMPEG_AVAILABLE, OPENCV_AVAILABLE, MOVIEPY_AVAILABLE

print("=" * 70)
print("AUDIO EXTRACTION - COMPLETE STATUS")
print("=" * 70)

print(f"\n📊 Installation Status:")
print(f"   1. FFmpeg (System):  {'✓ INSTALLED' if FFMPEG_AVAILABLE else '✗ Not installed'}")
print(f"   2. OpenCV (Python):  {'✓ INSTALLED' if OPENCV_AVAILABLE else '✗ Not installed'}")
print(f"   3. MoviePy (Python): {'✓ INSTALLED' if MOVIEPY_AVAILABLE else '✗ Not installed'}")

print(f"\n🎯 Extraction Priority Chain:")
print(f"   1st choice: FFmpeg     {'[READY]' if FFMPEG_AVAILABLE else '[SKIP]'}")
print(f"   2nd choice: OpenCV     {'[READY]' if OPENCV_AVAILABLE else '[SKIP]'}")
print(f"   3rd choice: MoviePy    {'[READY]' if MOVIEPY_AVAILABLE else '[SKIP]'}")

# Determine which will be used
if FFMPEG_AVAILABLE:
    active_method = "FFmpeg (FASTEST - ~1 second for 1-min video)"
elif OPENCV_AVAILABLE:
    active_method = "OpenCV + system ffmpeg (FAST - ~2 seconds)"
elif MOVIEPY_AVAILABLE:
    active_method = "MoviePy (SLOW - ~30-60 seconds)"
else:
    active_method = "NONE - Installation required!"

print(f"\n🚀 Active Method: {active_method}")

# Count available methods
available_count = sum([FFMPEG_AVAILABLE, OPENCV_AVAILABLE, MOVIEPY_AVAILABLE])
print(f"\n💡 You have {available_count}/3 methods available")

if available_count == 0:
    print("\n❌ PROBLEM: No audio extraction methods available!")
    print("\n   Quick fix (choose one):")
    print("   • Best:   choco install ffmpeg")
    print("   • Easy:   python -m pip install moviepy")
    print("   • Medium: python -m pip install opencv-python")
elif available_count == 3:
    print("\n✅ EXCELLENT: All methods available for maximum reliability!")
elif available_count >= 1:
    print("\n✅ GOOD: Audio extraction will work!")
    if not FFMPEG_AVAILABLE:
        print("\n   💡 Tip: Install FFmpeg for 10-50x faster extraction:")
        print("      choco install ffmpeg")

print("\n" + "=" * 70)
print("METHOD COMPARISON")
print("=" * 70)

methods = [
    ("FFmpeg", FFMPEG_AVAILABLE, "⭐⭐⭐⭐⭐", "0.5-2s", "Best"),
    ("OpenCV", OPENCV_AVAILABLE, "⭐⭐⭐⭐", "1-3s", "Good"),
    ("MoviePy", MOVIEPY_AVAILABLE, "⭐⭐", "30-120s", "Slow")
]

print(f"\n{'Method':<12} {'Status':<12} {'Speed':<10} {'Time':<12} {'Rating'}")
print("-" * 70)
for method, available, speed, time, rating in methods:
    status = "✓ READY" if available else "✗ Missing"
    print(f"{method:<12} {status:<12} {speed:<10} {time:<12} {rating}")

print("\n" + "=" * 70)

# Test with audio confidence detector
print("\nTesting AudioConfidenceDetector initialization...")
try:
    detector = AudioConfidenceDetector(model_path='models/audio_confidence.pkl')
    print("✓ AudioConfidenceDetector ready for video-to-audio extraction")
    print(f"  Sample rate: {detector.sr} Hz")
    print(f"  MFCC coefficients: {detector.n_mfcc}")
except Exception as e:
    print(f"✗ Error initializing detector: {e}")

print("\n" + "=" * 70)

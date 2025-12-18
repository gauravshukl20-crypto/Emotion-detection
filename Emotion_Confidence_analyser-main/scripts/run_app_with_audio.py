"""
Launch the enhanced Streamlit app with real-time audio capture.
"""

import subprocess
import sys
from pathlib import Path

def main():
    # Get project root
    project_root = Path(__file__).parent.parent
    app_path = project_root / "src" / "app_with_audio.py"
    
    if not app_path.exists():
        print(f"❌ App file not found: {app_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("🎭 EMOTION & CONFIDENCE ANALYZER (with Real-Time Audio)")
    print("=" * 70)
    print()
    print("Features:")
    print("  ✓ Real-time webcam emotion detection")
    print("  ✓ Live microphone audio confidence analysis")
    print("  ✓ Combined multimodal predictions")
    print("  ✓ Temporal smoothing for stability")
    print()
    print("Controls:")
    print("  - Select 'Webcam + Microphone' mode")
    print("  - Enable microphone in sidebar")
    print("  - Click START to begin capture")
    print("  - Click STOP to end session")
    print()
    print("Starting Streamlit app...")
    print("=" * 70)
    print()
    
    # Run streamlit
    try:
        subprocess.run([
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port=8501",
            "--server.address=localhost"
        ])
    except KeyboardInterrupt:
        print("\n\n✓ App stopped by user")
    except Exception as e:
        print(f"\n❌ Error running app: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

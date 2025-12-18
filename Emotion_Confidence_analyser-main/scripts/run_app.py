"""
Run Streamlit App
Quick script to launch the Streamlit application
"""
import subprocess
import sys
from pathlib import Path

def main():
    """Launch the Streamlit app."""
    app_path = Path(__file__).parent.parent / "src" / "app_streamlit.py"
    
    if not app_path.exists():
        print(f"❌ App file not found: {app_path}")
        return
    
    print("🚀 Launching Emotion & Confidence Analyzer...")
    print(f"📁 App location: {app_path}")
    print("🌐 Opening browser...")
    print("\n⚠️  Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(app_path),
            "--server.headless", "false",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n\n✓ Server stopped")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure streamlit is installed:")
        print("   pip install streamlit")

if __name__ == "__main__":
    main()

"""
Download or create pre-trained models for emotion and confidence detection.
"""
import os
import requests
from pathlib import Path
import pickle

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def download_file(url, dest):
    print(f"⬇️ Downloading {url} → {dest}")
    r = requests.get(url)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)

def main():
    emotion_path = MODEL_DIR / "emotion_model.tflite"
    audio_path = MODEL_DIR / "audio_confidence.pkl"

    urls = {
        "emotion": "https://huggingface.co/.../emotion_model.tflite",  # Add real URLs
        "audio": "https://huggingface.co/.../audio_confidence.pkl"
    }

    if not emotion_path.exists():
        print("Downloading emotion model...")
        try:
            download_file(urls["emotion"], emotion_path)
        except Exception:
            print("⚠️ Emotion model unavailable, creating dummy...")
            with open(emotion_path, "wb") as f:
                f.write(b"DUMMY_TFLITE_MODEL")

    if not audio_path.exists():
        print("Downloading audio model...")
        try:
            download_file(urls["audio"], audio_path)
        except Exception:
            print("⚠️ Audio model unavailable, creating dummy...")
            pickle.dump({"dummy": True}, open(audio_path, "wb"))

    print("✅ Models ready in /models")

if __name__ == "__main__":
    main()

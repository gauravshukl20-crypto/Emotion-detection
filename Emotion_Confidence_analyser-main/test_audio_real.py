import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, 'src')

from src.audio_confidence import AudioConfidenceDetector

print("=" * 60)
print("TESTING AUDIO CONFIDENCE WITH REAL FEATURE EXTRACTION")
print("=" * 60)

# Initialize detector with model
detector = AudioConfidenceDetector(model_path='models/audio_confidence.pkl')

# Simulate different audio characteristics
print("\nSimulating 5 different audio patterns:")

# Test 1: Low energy, stable pitch (shy speaker)
audio1 = np.random.randn(16000 * 2) * 0.05  # Very quiet
result1 = detector.process_audio_chunk(audio1)
print(f"\n1. Quiet/Shy Speaker:")
print(f"   Audio confidence: {result1['audio_confidence']:.4f} ({result1['audio_confidence']*100:.2f}%)")

# Test 2: High energy, variable pitch (excited speaker)
audio2 = np.random.randn(16000 * 2) * 0.5  # Loud
result2 = detector.process_audio_chunk(audio2)
print(f"\n2. Loud/Excited Speaker:")
print(f"   Audio confidence: {result2['audio_confidence']:.4f} ({result2['audio_confidence']*100:.2f}%)")

# Test 3: Medium energy with sine wave (monotone)
t = np.linspace(0, 2, 16000 * 2)
audio3 = 0.2 * np.sin(2 * np.pi * 200 * t)  # 200Hz monotone
result3 = detector.process_audio_chunk(audio3)
print(f"\n3. Monotone Speaker:")
print(f"   Audio confidence: {result3['audio_confidence']:.4f} ({result3['audio_confidence']*100:.2f}%)")

# Test 4: Varying pitch (expressive)
audio4 = 0.3 * (np.sin(2 * np.pi * (100 + 50 * np.sin(t)) * t))
result4 = detector.process_audio_chunk(audio4)
print(f"\n4. Expressive Speaker:")
print(f"   Audio confidence: {result4['audio_confidence']:.4f} ({result4['audio_confidence']*100:.2f}%)")

# Test 5: Silence
audio5 = np.zeros(16000 * 2)
result5 = detector.process_audio_chunk(audio5)
print(f"\n5. Silence:")
print(f"   Audio confidence: {result5['audio_confidence']:.4f} ({result5['audio_confidence']*100:.2f}%)")

print("\n" + "=" * 60)
print("CHECKING FEATURE EXTRACTION")
print("=" * 60)

# Extract features from one sample
features = detector.extract_all_features(audio2)
print(f"\nTotal features extracted: {len(features)}")
print(f"\nFeature samples:")
for i, (name, value) in enumerate(list(features.items())[:10]):
    print(f"  {name}: {value:.6f}")

print(f"\nFeature value ranges:")
feature_values = list(features.values())
print(f"  Min: {min(feature_values):.6f}")
print(f"  Max: {max(feature_values):.6f}")
print(f"  Mean: {np.mean(feature_values):.6f}")
print(f"  Std: {np.std(feature_values):.6f}")

print("\n" + "=" * 60)

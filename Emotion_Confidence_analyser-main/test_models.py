import tensorflow as tf
import numpy as np
import pickle

print("=" * 60)
print("TESTING VIDEO MODEL")
print("=" * 60)

model = tf.keras.models.load_model('models/emotion_model.keras')
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print(f"\nModel loaded. Testing with random inputs:")
emotion_counts = {e: 0 for e in emotions}

for i in range(20):
    test_input = np.random.rand(1, 48, 48, 1).astype('float32')
    pred = model.predict(test_input, verbose=0)
    predicted_emotion = emotions[np.argmax(pred)]
    emotion_counts[predicted_emotion] += 1
    if i < 5:
        print(f"  Test {i+1}: {predicted_emotion} (confidence={np.max(pred):.3f})")

print(f"\nEmotion distribution across 20 random tests:")
for emotion, count in emotion_counts.items():
    print(f"  {emotion}: {count}/20 ({count*5}%)")

if emotion_counts['happy'] > 15:
    print("\n⚠️  WARNING: Model is heavily biased towards 'happy' emotion!")

print("\n" + "=" * 60)
print("TESTING AUDIO MODEL")
print("=" * 60)

with open('models/audio_confidence.pkl', 'rb') as f:
    model_data = pickle.load(f)
    
if isinstance(model_data, dict):
    audio_model = model_data['model']
    feature_names = model_data.get('feature_names', [])
    print(f"✓ Audio model loaded (dict format)")
    print(f"  Feature names count: {len(feature_names)}")
    print(f"  First 5 features: {feature_names[:5] if feature_names else 'None'}")
else:
    audio_model = model_data
    print(f"✓ Audio model loaded (raw model format)")

# Test with random features
n_features = len(feature_names) if feature_names else 26
print(f"\nTesting audio model with {n_features} random features:")

for i in range(5):
    test_features = np.random.rand(1, n_features)
    try:
        pred = audio_model.predict(test_features)
        print(f"  Test {i+1}: confidence={pred[0]:.4f} ({pred[0]*100:.2f}%)")
    except Exception as e:
        print(f"  Test {i+1}: ERROR - {e}")

print("\n" + "=" * 60)

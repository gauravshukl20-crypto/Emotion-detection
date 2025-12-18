"""
Model Loading Utilities
Functions for loading and managing models
"""

import os
import pickle
import json
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

class ModelLoader:
    """Load and manage ML models."""
    
    def __init__(self, models_dir: str = 'models'):
        """
        Initialize model loader.
        
        Args:
            models_dir: Directory containing model files
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_models = {}
    
    def load_tflite_model(self, model_path: str, model_name: str = None):
        """
        Load TensorFlow Lite model.
        
        Args:
            model_path: Path to .tflite file
            model_name: Name to store model under
            
        Returns:
            TFLite interpreter
        """
        try:
            import tensorflow as tf
            
            full_path = self.models_dir / model_path
            
            if not full_path.exists():
                raise FileNotFoundError(f"Model not found: {full_path}")
            
            interpreter = tf.lite.Interpreter(model_path=str(full_path))
            interpreter.allocate_tensors()
            
            # Store model
            if model_name is None:
                model_name = Path(model_path).stem
            
            self.loaded_models[model_name] = {
                'type': 'tflite',
                'interpreter': interpreter,
                'input_details': interpreter.get_input_details(),
                'output_details': interpreter.get_output_details()
            }
            
            print(f"✓ Loaded TFLite model: {model_name}")
            return interpreter
            
        except Exception as e:
            print(f"✗ Failed to load TFLite model: {e}")
            return None
    
    def load_onnx_model(self, model_path: str, model_name: str = None):
        """
        Load ONNX model.
        
        Args:
            model_path: Path to .onnx file
            model_name: Name to store model under
            
        Returns:
            ONNX session
        """
        try:
            import onnxruntime as ort
            
            full_path = self.models_dir / model_path
            
            if not full_path.exists():
                raise FileNotFoundError(f"Model not found: {full_path}")
            
            session = ort.InferenceSession(str(full_path))
            
            # Store model
            if model_name is None:
                model_name = Path(model_path).stem
            
            self.loaded_models[model_name] = {
                'type': 'onnx',
                'session': session,
                'input_names': [i.name for i in session.get_inputs()],
                'output_names': [o.name for o in session.get_outputs()]
            }
            
            print(f"✓ Loaded ONNX model: {model_name}")
            return session
            
        except Exception as e:
            print(f"✗ Failed to load ONNX model: {e}")
            return None
    
    def load_sklearn_model(self, model_path: str, model_name: str = None):
        """
        Load scikit-learn model from pickle.
        
        Args:
            model_path: Path to .pkl file
            model_name: Name to store model under
            
        Returns:
            Loaded model
        """
        try:
            full_path = self.models_dir / model_path
            
            if not full_path.exists():
                raise FileNotFoundError(f"Model not found: {full_path}")
            
            with open(full_path, 'rb') as f:
                model = pickle.load(f)
            
            # Store model
            if model_name is None:
                model_name = Path(model_path).stem
            
            self.loaded_models[model_name] = {
                'type': 'sklearn',
                'model': model
            }
            
            print(f"✓ Loaded sklearn model: {model_name}")
            return model
            
        except Exception as e:
            print(f"✗ Failed to load sklearn model: {e}")
            return None
    
    def load_model_config(self, config_path: str = 'model_config.json') -> Dict:
        """
        Load model configuration.
        
        Args:
            config_path: Path to config JSON file
            
        Returns:
            Configuration dictionary
        """
        full_path = self.models_dir / config_path
        
        if not full_path.exists():
            print(f"✗ Config file not found: {full_path}")
            return {}
        
        with open(full_path, 'r') as f:
            config = json.load(f)
        
        print(f"✓ Loaded model config")
        return config
    
    def save_model_config(self, config: Dict, config_path: str = 'model_config.json'):
        """
        Save model configuration.
        
        Args:
            config: Configuration dictionary
            config_path: Path to save config
        """
        full_path = self.models_dir / config_path
        
        with open(full_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✓ Saved model config to {full_path}")
    
    def get_model(self, model_name: str) -> Optional[Any]:
        """
        Get loaded model by name.
        
        Args:
            model_name: Name of model
            
        Returns:
            Model object or None
        """
        if model_name not in self.loaded_models:
            print(f"✗ Model '{model_name}' not loaded")
            return None
        
        model_info = self.loaded_models[model_name]
        
        if model_info['type'] == 'tflite':
            return model_info['interpreter']
        elif model_info['type'] == 'onnx':
            return model_info['session']
        elif model_info['type'] == 'sklearn':
            return model_info['model']
        
        return None
    
    def get_model_info(self, model_name: str) -> Optional[Dict]:
        """Get information about loaded model."""
        return self.loaded_models.get(model_name)
    
    def list_loaded_models(self) -> list:
        """List all loaded models."""
        return list(self.loaded_models.keys())
    
    def predict_tflite(self, model_name: str, input_data: np.ndarray) -> np.ndarray:
        """
        Run prediction with TFLite model.
        
        Args:
            model_name: Name of loaded model
            input_data: Input tensor
            
        Returns:
            Output tensor
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Model '{model_name}' not loaded")
        
        model_info = self.loaded_models[model_name]
        
        if model_info['type'] != 'tflite':
            raise ValueError(f"Model '{model_name}' is not a TFLite model")
        
        interpreter = model_info['interpreter']
        input_details = model_info['input_details']
        output_details = model_info['output_details']
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output tensor
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        return output_data
    
    def predict_onnx(self, model_name: str, input_data: Dict[str, np.ndarray]) -> list:
        """
        Run prediction with ONNX model.
        
        Args:
            model_name: Name of loaded model
            input_data: Dictionary of input_name: input_tensor
            
        Returns:
            List of output tensors
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Model '{model_name}' not loaded")
        
        model_info = self.loaded_models[model_name]
        
        if model_info['type'] != 'onnx':
            raise ValueError(f"Model '{model_name}' is not an ONNX model")
        
        session = model_info['session']
        
        # Run inference
        outputs = session.run(None, input_data)
        
        return outputs
    
    def predict_sklearn(self, model_name: str, input_data: np.ndarray) -> np.ndarray:
        """
        Run prediction with sklearn model.
        
        Args:
            model_name: Name of loaded model
            input_data: Input features
            
        Returns:
            Predictions
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Model '{model_name}' not loaded")
        
        model_info = self.loaded_models[model_name]
        
        if model_info['type'] != 'sklearn':
            raise ValueError(f"Model '{model_name}' is not an sklearn model")
        
        model = model_info['model']
        
        # Run prediction
        predictions = model.predict(input_data)
        
        return predictions


def create_default_model_config() -> Dict:
    """Create default model configuration."""
    return {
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
            }
        },
        "audio_model": {
            "path": "audio_confidence.pkl",
            "type": "sklearn",
            "input_features": 50,
            "output_type": "regression",
            "feature_extraction": {
                "sr": 22050,
                "n_mfcc": 13,
                "hop_length": 512
            }
        },
        "combined_weights": {
            "visual": 0.6,
            "audio": 0.4
        }
    }


def download_pretrained_models(output_dir: str = 'models'):
    """
    Download pre-trained models (placeholder function).
    
    In production, this would download models from cloud storage.
    """
    print("Downloading pre-trained models...")
    print("✗ This is a placeholder function.")
    print("  In production, implement actual download logic.")
    print("  Models should be trained separately or downloaded from cloud storage.")
    
    # Create dummy files for demonstration
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create config file
    config = create_default_model_config()
    config_path = output_path / 'model_config.json'
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Created model config at {config_path}")


if __name__ == "__main__":
    print("Testing model loader...")
    
    # Create model loader
    loader = ModelLoader()
    
    # Create default config
    config = create_default_model_config()
    loader.save_model_config(config)
    
    # Load config
    loaded_config = loader.load_model_config()
    print(f"\n✓ Config loaded with {len(loaded_config)} models defined")
    
    print("\n✓ Model loader tests passed!")
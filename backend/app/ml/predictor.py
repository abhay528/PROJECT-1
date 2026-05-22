"""Prediction module for compression algorithm selection using trained ML model."""

import os
import logging
import numpy as np
import joblib

from backend.app.ml.feature_extractor import FileFeatureExtractor

logger = logging.getLogger(__name__)


class AlgorithmPredictor:
    """Predicts the best compression algorithm for given file data using a trained model."""

    VALID_ALGORITHMS = ['huffman', 'lzw', 'deflate', 'lzma', 'brotli', 'zstd']

    def __init__(self, model_path: str = None):
        """Initialize the predictor.

        Args:
            model_path: Path to the saved model file. Defaults to the standard model location.
        """
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'model', 'compressor_model.joblib'
            )
        self.model_path = model_path
        self.model = None
        self.feature_extractor = FileFeatureExtractor()

    def load_model(self):
        """Load saved model from disk. Call at app startup.

        If the model file is not found, logs a warning and sets self.model to None,
        causing predictions to use the fallback heuristic.
        """
        try:
            self.model = joblib.load(self.model_path)
            logger.info(f"Model loaded successfully from {self.model_path}")
        except FileNotFoundError:
            logger.warning(
                f"Model file not found at {self.model_path}. "
                "Predictions will use fallback heuristic."
            )
            self.model = None
        except Exception as e:
            logger.warning(
                f"Failed to load model from {self.model_path}: {e}. "
                "Predictions will use fallback heuristic."
            )
            self.model = None

    def predict(self, data: bytes) -> str:
        """Predict best compression algorithm for given file data.

        Args:
            data: Raw file bytes to analyze.

        Returns:
            Name of the recommended compression algorithm.
        """
        features = self.feature_extractor.extract(data)
        vector = self.feature_extractor.extract_feature_vector(data)

        if self.model is not None:
            prediction = self.model.predict(vector.reshape(1, -1))[0]
            if prediction in self.VALID_ALGORITHMS:
                return prediction

        return self._fallback_predict(features)

    def predict_with_confidence(self, data: bytes) -> dict:
        """Predict with probability scores for all algorithms.

        Args:
            data: Raw file bytes to analyze.

        Returns:
            Dictionary with 'algorithm', 'confidence', and 'all_probabilities'.
        """
        features = self.feature_extractor.extract(data)
        vector = self.feature_extractor.extract_feature_vector(data)

        if self.model is not None:
            proba = self.model.predict_proba(vector.reshape(1, -1))[0]
            classes = self.model.classes_
            prob_dict = {cls: float(p) for cls, p in zip(classes, proba)}
            best_idx = np.argmax(proba)
            algorithm = classes[best_idx]
            confidence = float(proba[best_idx])

            return {
                'algorithm': algorithm,
                'confidence': confidence,
                'all_probabilities': prob_dict,
            }

        # Fallback when no model
        algorithm = self._fallback_predict(features)
        return {
            'algorithm': algorithm,
            'confidence': 0.5,
            'all_probabilities': {alg: 0.5 if alg == algorithm else 0.1 for alg in self.VALID_ALGORITHMS},
        }

    def _fallback_predict(self, features: dict) -> str:
        """Heuristic prediction when model is unavailable.

        Args:
            features: Dictionary of extracted features from FileFeatureExtractor.

        Returns:
            Name of the recommended compression algorithm based on heuristics.
        """
        entropy = features['shannon_entropy']
        printable_ratio = features['printable_char_ratio']

        if entropy > 7.5:
            return 'zstd'
        elif printable_ratio > 0.85 and entropy < 5.0:
            return 'brotli'
        elif entropy < 2.5:
            return 'huffman'
        elif printable_ratio > 0.7:
            return 'deflate'
        else:
            return 'lzma'

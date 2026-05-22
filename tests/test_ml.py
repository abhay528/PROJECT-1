"""Tests for ML pipeline (feature extraction and prediction)."""

import os
import numpy as np
import pytest

from backend.app.ml import FileFeatureExtractor, AlgorithmPredictor


class TestFeatureExtractor:
    """Tests for FileFeatureExtractor."""

    def setup_method(self):
        self.extractor = FileFeatureExtractor()

    def test_extract_returns_all_keys(self, sample_text):
        features = self.extractor.extract(sample_text)
        expected_keys = [
            "shannon_entropy",
            "log_file_size",
            "null_byte_ratio",
            "printable_char_ratio",
            "unique_byte_count",
            "top_16_byte_freqs",
            "compressibility_score",
        ]
        for key in expected_keys:
            assert key in features, f"Missing key: {key}"

    def test_entropy_all_same_bytes(self):
        data = b'\x00' * 1000
        features = self.extractor.extract(data)
        assert features["shannon_entropy"] == 0.0

    def test_entropy_high_for_random(self):
        # Use a large random-like dataset
        import hashlib
        data = b""
        for i in range(1000):
            data += hashlib.sha256(str(i).encode()).digest()
        features = self.extractor.extract(data)
        assert features["shannon_entropy"] > 7.0

    def test_printable_ratio_text(self, sample_text):
        features = self.extractor.extract(sample_text)
        assert features["printable_char_ratio"] > 0.9

    def test_printable_ratio_binary(self, sample_binary):
        features = self.extractor.extract(sample_binary)
        assert features["printable_char_ratio"] < 0.5

    def test_null_byte_ratio(self):
        # 100 null bytes out of 400 total
        data = b'\x00' * 100 + b'\x01' * 300
        features = self.extractor.extract(data)
        assert abs(features["null_byte_ratio"] - 0.25) < 0.01

    def test_feature_vector_shape(self, sample_text):
        vector = self.extractor.extract_feature_vector(sample_text)
        assert vector.shape == (22,)

    def test_empty_data(self):
        features = self.extractor.extract(b"")
        assert features["shannon_entropy"] == 0.0
        assert features["null_byte_ratio"] == 0.0
        assert features["unique_byte_count"] == 0


class TestPredictor:
    """Tests for AlgorithmPredictor."""

    def setup_method(self):
        self.predictor = AlgorithmPredictor()
        self.predictor.load_model()

    def test_predict_returns_valid_algorithm(self, sample_text):
        result = self.predictor.predict(sample_text)
        assert result in ['huffman', 'lzw', 'deflate', 'lzma', 'brotli', 'zstd']

    def test_predict_with_confidence(self, sample_text):
        result = self.predictor.predict_with_confidence(sample_text)
        assert 'algorithm' in result
        assert 'confidence' in result
        assert 'all_probabilities' in result
        assert result['algorithm'] in ['huffman', 'lzw', 'deflate', 'lzma', 'brotli', 'zstd']
        assert 0.0 <= result['confidence'] <= 1.0

    def test_fallback_prediction(self, sample_text):
        """Test that predictor with non-existent model path still returns a valid algorithm."""
        predictor = AlgorithmPredictor(model_path="/nonexistent/path/model.joblib")
        predictor.load_model()
        result = predictor.predict(sample_text)
        assert result in ['huffman', 'lzw', 'deflate', 'lzma', 'brotli', 'zstd']

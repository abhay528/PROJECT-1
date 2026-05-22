"""Feature extraction from raw file bytes for ML-based compression prediction."""

import math
import numpy as np
from collections import Counter


class FileFeatureExtractor:
    """Extracts statistical features from file data for compression algorithm prediction."""

    def extract(self, data: bytes) -> dict:
        """Extract features from raw file bytes for ML prediction.

        Args:
            data: Raw file bytes to analyze.

        Returns:
            Dictionary containing all extracted features.
        """
        length = len(data)

        if length == 0:
            return {
                "shannon_entropy": 0.0,
                "byte_frequency": [0.0] * 256,
                "log_file_size": 0.0,
                "null_byte_ratio": 0.0,
                "printable_char_ratio": 0.0,
                "unique_byte_count": 0,
                "top_16_byte_freqs": [0.0] * 16,
                "compressibility_score": 100.0,
            }

        # Byte frequency histogram
        byte_counts = Counter(data)
        byte_frequency = [byte_counts.get(i, 0) / length for i in range(256)]

        # Shannon entropy
        shannon_entropy = 0.0
        for freq in byte_frequency:
            if freq > 0:
                shannon_entropy -= freq * math.log2(freq)

        # Log file size
        log_file_size = math.log10(length + 1)

        # Null byte ratio
        null_byte_ratio = byte_counts.get(0, 0) / length

        # Printable character ratio (ASCII 32-126)
        printable_count = sum(
            byte_counts.get(i, 0) for i in range(32, 127)
        )
        printable_char_ratio = printable_count / length

        # Unique byte count
        unique_byte_count = len(byte_counts)

        # Top 16 byte frequencies sorted descending
        sorted_freqs = sorted(byte_frequency, reverse=True)
        top_16_byte_freqs = sorted_freqs[:16]

        # Compressibility score: (8 - entropy) / 8 * 100, clamped 0-100
        compressibility_score = max(0.0, min(100.0, (8.0 - shannon_entropy) / 8.0 * 100.0))

        return {
            "shannon_entropy": shannon_entropy,
            "byte_frequency": byte_frequency,
            "log_file_size": log_file_size,
            "null_byte_ratio": null_byte_ratio,
            "printable_char_ratio": printable_char_ratio,
            "unique_byte_count": unique_byte_count,
            "top_16_byte_freqs": top_16_byte_freqs,
            "compressibility_score": compressibility_score,
        }

    def extract_feature_vector(self, data: bytes) -> np.ndarray:
        """Return flat feature vector for ML model input.

        The vector contains 22 features:
        - 6 scalar features: shannon_entropy, log_file_size, null_byte_ratio,
          printable_char_ratio, unique_byte_count/256.0, compressibility_score/100.0
        - 16 top byte frequencies (sorted descending)

        Args:
            data: Raw file bytes to analyze.

        Returns:
            numpy array of shape (22,) with extracted features.
        """
        features = self.extract(data)

        scalar_features = [
            features["shannon_entropy"],
            features["log_file_size"],
            features["null_byte_ratio"],
            features["printable_char_ratio"],
            features["unique_byte_count"] / 256.0,
            features["compressibility_score"] / 100.0,
        ]

        vector = scalar_features + features["top_16_byte_freqs"]
        return np.array(vector, dtype=np.float64)

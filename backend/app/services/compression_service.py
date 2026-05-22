"""Compression orchestration service combining ML prediction with algorithm execution."""

from __future__ import annotations

import time
import logging

from backend.app.ml.feature_extractor import FileFeatureExtractor
from backend.app.ml.predictor import AlgorithmPredictor
from backend.app.core.security import file_validator

logger = logging.getLogger(__name__)


class CompressionService:
    """Orchestrates file analysis and compression using ML-predicted algorithms."""

    def __init__(self):
        self.feature_extractor = FileFeatureExtractor()
        self.predictor = AlgorithmPredictor()

    def load_model(self):
        """Load the ML model. Should be called at app startup."""
        self.predictor.load_model()

    def analyze_file(self, data: bytes, filename: str) -> dict:
        """Analyze a file and predict the best compression algorithm.

        Args:
            data: Raw file bytes.
            filename: Original filename.

        Returns:
            Dictionary matching the AnalysisResult schema.
        """
        features = self.feature_extractor.extract(data)
        prediction = self.predictor.predict_with_confidence(data)
        file_type = file_validator.detect_file_type(data)

        entropy = features["shannon_entropy"]
        if entropy < 3.0:
            entropy_level = "low"
        elif entropy < 6.0:
            entropy_level = "medium"
        else:
            entropy_level = "high"

        return {
            "filename": filename,
            "file_type": file_type,
            "file_size": len(data),
            "shannon_entropy": features["shannon_entropy"],
            "compressibility_score": features["compressibility_score"],
            "printable_char_ratio": features["printable_char_ratio"],
            "null_byte_ratio": features["null_byte_ratio"],
            "unique_byte_count": features["unique_byte_count"],
            "predicted_algorithm": prediction["algorithm"],
            "confidence": prediction["confidence"],
            "algorithm_probabilities": prediction["all_probabilities"],
            "entropy_level": entropy_level,
            "is_compressible": features["compressibility_score"] > 20,
        }

    def compress_file(
        self, data: bytes, filename: str, algorithm_hint: str | None = None
    ) -> tuple[bytes, dict]:
        """Compress file data using the predicted or specified algorithm.

        Args:
            data: Raw file bytes to compress.
            filename: Original filename.
            algorithm_hint: Optional algorithm name to use instead of prediction.

        Returns:
            Tuple of (compressed_bytes, stats_dict matching CompressionStats schema).
        """
        from backend.app.algorithms import ALGORITHM_REGISTRY

        # Get prediction
        prediction = self.predictor.predict_with_confidence(data)
        predicted_algorithm = prediction["algorithm"]
        confidence = prediction["confidence"]

        # Determine which algorithm to use
        if algorithm_hint and algorithm_hint in ALGORITHM_REGISTRY:
            chosen_algorithm = algorithm_hint
        else:
            chosen_algorithm = predicted_algorithm

        # For small files (<100KB), try top 3 and pick best
        if len(data) < 100 * 1024:
            probs = prediction["all_probabilities"]
            sorted_algos = sorted(probs.keys(), key=lambda k: probs[k], reverse=True)
            top_algos = sorted_algos[:3]

            if algorithm_hint and algorithm_hint in ALGORITHM_REGISTRY:
                # Use the hint directly
                top_algos = [algorithm_hint]

            best_compressed = None
            best_algo = chosen_algorithm
            best_ratio = float("inf")

            start = time.perf_counter()
            for algo_name in top_algos:
                if algo_name not in ALGORITHM_REGISTRY:
                    continue
                try:
                    compressor = ALGORITHM_REGISTRY[algo_name]
                    compressed = compressor.compress(data)
                    ratio = len(compressed) / len(data) if len(data) > 0 else 1.0
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_compressed = compressed
                        best_algo = algo_name
                except Exception as e:
                    logger.warning(f"Algorithm {algo_name} failed: {e}")
                    continue
            elapsed_ms = (time.perf_counter() - start) * 1000

            if best_compressed is None:
                # Fallback: use deflate
                compressor = ALGORITHM_REGISTRY["deflate"]
                start = time.perf_counter()
                best_compressed = compressor.compress(data)
                elapsed_ms = (time.perf_counter() - start) * 1000
                best_algo = "deflate"

            compressed_data = best_compressed
            algorithm_used = best_algo
        else:
            # For larger files, use the chosen algorithm directly
            compressor = ALGORITHM_REGISTRY[chosen_algorithm]
            start = time.perf_counter()
            compressed_data = compressor.compress(data)
            elapsed_ms = (time.perf_counter() - start) * 1000
            algorithm_used = chosen_algorithm

        original_size = len(data)
        compressed_size = len(compressed_data)
        compression_ratio = compressed_size / original_size if original_size > 0 else 1.0
        space_saved_bytes = original_size - compressed_size
        space_saved_percent = (
            (space_saved_bytes / original_size * 100) if original_size > 0 else 0.0
        )

        stats = {
            "original_size": original_size,
            "compressed_size": compressed_size,
            "compression_ratio": round(compression_ratio, 4),
            "space_saved_bytes": space_saved_bytes,
            "space_saved_percent": round(space_saved_percent, 2),
            "algorithm_used": algorithm_used,
            "time_taken_ms": round(elapsed_ms, 2),
            "predicted_algorithm": predicted_algorithm,
            "confidence": round(confidence, 4),
        }

        return compressed_data, stats


compression_service = CompressionService()

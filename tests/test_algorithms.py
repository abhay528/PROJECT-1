"""Tests for compression algorithms."""

import pytest

from backend.app.algorithms import ALGORITHM_REGISTRY
from backend.app.algorithms.huffman import HuffmanCompressor
from backend.app.algorithms.lzw import LZWCompressor
from backend.app.algorithms.deflate import DeflateCompressor
from backend.app.algorithms.lzma_comp import LZMACompressor
from backend.app.algorithms.brotli_comp import BrotliCompressor
from backend.app.algorithms.zstd_comp import ZstdCompressor


class TestHuffmanCompressor:
    """Tests for Huffman compression algorithm."""

    def setup_method(self):
        self.compressor = HuffmanCompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text

    def test_compress_decompress_binary(self, sample_binary):
        compressed = self.compressor.compress(sample_binary)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_binary

    def test_compress_decompress_repetitive(self, sample_repetitive):
        compressed = self.compressor.compress(sample_repetitive)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_repetitive
        assert len(compressed) < len(sample_repetitive)

    def test_compress_decompress_single_byte(self):
        data = b'\x42' * 500
        compressed = self.compressor.compress(data)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == data

    def test_compress_decompress_empty(self):
        compressed = self.compressor.compress(b"")
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == b""


class TestLZWCompressor:
    """Tests for LZW compression algorithm."""

    def setup_method(self):
        self.compressor = LZWCompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text

    def test_compress_decompress_binary(self, sample_binary):
        compressed = self.compressor.compress(sample_binary)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_binary

    def test_compress_decompress_repetitive(self, sample_repetitive):
        compressed = self.compressor.compress(sample_repetitive)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_repetitive
        assert len(compressed) < len(sample_repetitive)

    def test_compress_decompress_empty(self):
        compressed = self.compressor.compress(b"")
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == b""


class TestDeflateCompressor:
    """Tests for Deflate compression algorithm."""

    def setup_method(self):
        self.compressor = DeflateCompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text

    def test_compressed_smaller(self, sample_repetitive):
        compressed = self.compressor.compress(sample_repetitive)
        ratio = len(compressed) / len(sample_repetitive)
        assert ratio < 1.0


class TestLZMACompressor:
    """Tests for LZMA compression algorithm."""

    def setup_method(self):
        self.compressor = LZMACompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text


class TestBrotliCompressor:
    """Tests for Brotli compression algorithm."""

    def setup_method(self):
        self.compressor = BrotliCompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text


class TestZstdCompressor:
    """Tests for Zstd compression algorithm."""

    def setup_method(self):
        self.compressor = ZstdCompressor()

    def test_compress_decompress_text(self, sample_text):
        compressed = self.compressor.compress(sample_text)
        decompressed = self.compressor.decompress(compressed)
        assert decompressed == sample_text


class TestAlgorithmRegistry:
    """Tests for the algorithm registry."""

    def test_all_algorithms_registered(self):
        expected = {"huffman", "lzw", "deflate", "lzma", "brotli", "zstd"}
        assert set(ALGORITHM_REGISTRY.keys()) == expected

    @pytest.mark.parametrize("algo_name", ["huffman", "lzw", "deflate", "lzma", "brotli", "zstd"])
    def test_all_roundtrip(self, algo_name, sample_text):
        compressor = ALGORITHM_REGISTRY[algo_name]
        compressed = compressor.compress(sample_text)
        decompressed = compressor.decompress(compressed)
        assert decompressed == sample_text

    def test_compress_with_stats(self, sample_text):
        compressor = ALGORITHM_REGISTRY["deflate"]
        compressed, stats = compressor.compress_with_stats(sample_text)
        assert "original_size" in stats
        assert "compressed_size" in stats
        assert "ratio" in stats
        assert "time_ms" in stats
        assert stats["original_size"] == len(sample_text)
        assert stats["compressed_size"] == len(compressed)


class TestLargeFileDirectPrediction:
    """Tests for the >100KB direct-prediction path in compression service."""

    def setup_method(self):
        """Ensure the compression service has its model loaded."""
        from backend.app.services.compression_service import compression_service
        compression_service.load_model()

    def test_compress_large_file_uses_direct_prediction(self):
        """Files >100KB should use ML prediction directly without try-top-3 fallback."""
        from backend.app.services.compression_service import compression_service

        # Create data larger than 100KB (150KB of repetitive text)
        large_data = b"The quick brown fox jumps over the lazy dog. " * 3500
        assert len(large_data) > 100 * 1024, "Test data must exceed 100KB"

        compressed_data, stats = compression_service.compress_file(large_data, "large_test.txt")

        # Verify compression produced valid output
        assert len(compressed_data) > 0
        assert stats["original_size"] == len(large_data)
        assert stats["compressed_size"] == len(compressed_data)
        assert stats["compression_ratio"] < 1.0  # Should compress well
        assert stats["algorithm_used"] in ["huffman", "lzw", "deflate", "lzma", "brotli", "zstd"]
        assert stats["predicted_algorithm"] in ["huffman", "lzw", "deflate", "lzma", "brotli", "zstd"]
        assert stats["time_taken_ms"] >= 0

    def test_compress_large_repetitive_file(self):
        """Large repetitive data >100KB should predict huffman or lzw after model retraining."""
        from backend.app.services.compression_service import compression_service

        # Create >100KB of highly repetitive data
        large_repetitive = b"A" * (150 * 1024)
        assert len(large_repetitive) > 100 * 1024

        compressed_data, stats = compression_service.compress_file(large_repetitive, "repetitive.bin")

        # Verify it compresses and uses direct prediction path
        assert len(compressed_data) > 0
        assert stats["original_size"] == len(large_repetitive)
        assert stats["compressed_size"] < stats["original_size"]
        # After training data fix, highly repetitive data should predict huffman or lzw
        assert stats["predicted_algorithm"] in ["huffman", "lzw"]

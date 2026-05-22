"""Tests for API endpoints."""

import json
import pytest


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_check(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestAnalyzeEndpoint:
    """Tests for the /api/analyze endpoint."""

    def test_analyze_text_file(self, client, sample_text):
        response = client.post(
            "/api/analyze",
            files={"file": ("test.txt", sample_text, "text/plain")},
        )
        assert response.status_code == 200
        data = response.json()
        # Check all AnalysisResult fields
        assert "filename" in data
        assert "file_type" in data
        assert "file_size" in data
        assert "shannon_entropy" in data
        assert "compressibility_score" in data
        assert "printable_char_ratio" in data
        assert "null_byte_ratio" in data
        assert "unique_byte_count" in data
        assert "predicted_algorithm" in data
        assert "confidence" in data
        assert "algorithm_probabilities" in data
        assert "entropy_level" in data
        assert "is_compressible" in data

    def test_analyze_binary_file(self, client, sample_binary):
        response = client.post(
            "/api/analyze",
            files={"file": ("test.bin", sample_binary, "application/octet-stream")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "file_type" in data
        assert "predicted_algorithm" in data

    def test_analyze_returns_valid_algorithm(self, client, sample_text):
        response = client.post(
            "/api/analyze",
            files={"file": ("test.txt", sample_text, "text/plain")},
        )
        data = response.json()
        valid_algorithms = ["huffman", "lzw", "deflate", "lzma", "brotli", "zstd"]
        assert data["predicted_algorithm"] in valid_algorithms


class TestCompressEndpoint:
    """Tests for the /api/compress endpoint."""

    def test_compress_text_file(self, client, sample_text):
        response = client.post(
            "/api/compress",
            files={"file": ("test.txt", sample_text, "text/plain")},
        )
        assert response.status_code == 200
        assert len(response.content) > 0

    def test_compress_has_stats_header(self, client, sample_text):
        response = client.post(
            "/api/compress",
            files={"file": ("test.txt", sample_text, "text/plain")},
        )
        assert "x-compression-stats" in response.headers
        stats = json.loads(response.headers["x-compression-stats"])
        assert isinstance(stats, dict)

    def test_compress_stats_fields(self, client, sample_text):
        response = client.post(
            "/api/compress",
            files={"file": ("test.txt", sample_text, "text/plain")},
        )
        stats = json.loads(response.headers["x-compression-stats"])
        required_fields = [
            "original_size",
            "compressed_size",
            "compression_ratio",
            "space_saved_bytes",
            "space_saved_percent",
            "algorithm_used",
            "time_taken_ms",
            "predicted_algorithm",
            "confidence",
        ]
        for field in required_fields:
            assert field in stats, f"Missing stats field: {field}"

    def test_compress_with_algorithm_hint(self, client, sample_text):
        response = client.post(
            "/api/compress",
            files={"file": ("test.txt", sample_text, "text/plain")},
            data={"algorithm": "deflate"},
        )
        assert response.status_code == 200
        stats = json.loads(response.headers["x-compression-stats"])
        assert stats["algorithm_used"] == "deflate"

    def test_compress_produces_smaller_output(self, client, sample_repetitive):
        response = client.post(
            "/api/compress",
            files={"file": ("test.txt", sample_repetitive, "text/plain")},
        )
        assert response.status_code == 200
        assert len(response.content) < len(sample_repetitive)

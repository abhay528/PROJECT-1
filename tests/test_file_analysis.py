"""Tests for file analysis utilities (type detection, sanitization, validation)."""

import pytest

from backend.app.core.security import file_validator
from backend.app.ml import FileFeatureExtractor


class TestFileTypeDetection:
    """Tests for magic byte file type detection."""

    def test_detect_pdf(self):
        data = b'%PDF-1.4 some pdf content here' + b'\x00' * 100
        assert file_validator.detect_file_type(data) == 'pdf'

    def test_detect_png(self):
        data = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        assert file_validator.detect_file_type(data) == 'png'

    def test_detect_jpeg(self):
        data = b'\xff\xd8\xff\xe0' + b'\x00' * 100
        assert file_validator.detect_file_type(data) == 'jpeg'

    def test_detect_gzip(self):
        data = b'\x1f\x8b\x08' + b'\x00' * 100
        assert file_validator.detect_file_type(data) == 'gzip'

    def test_detect_text(self):
        data = b'Hello world plain text content that is clearly readable ASCII text'
        assert file_validator.detect_file_type(data) == 'text'

    def test_detect_binary(self):
        data = bytes(range(256))
        assert file_validator.detect_file_type(data) == 'binary'


class TestFilenameSanitization:
    """Tests for filename sanitization."""

    def test_path_traversal_removed(self):
        result = file_validator.sanitize_filename("../../../etc/passwd")
        assert ".." not in result
        assert "/" not in result
        assert "\\" not in result

    def test_special_chars_removed(self):
        result = file_validator.sanitize_filename("file<script>.txt")
        # Special chars should be replaced with underscore
        assert "<" not in result
        assert ">" not in result
        assert result.endswith(".txt")

    def test_normal_filename_preserved(self):
        result = file_validator.sanitize_filename("document.pdf")
        assert result == "document.pdf"

    def test_long_filename_truncated(self):
        long_name = "a" * 300 + ".txt"
        result = file_validator.sanitize_filename(long_name)
        assert len(result) <= 200


class TestFileSizeValidation:
    """Tests for file size validation."""

    def test_valid_size_passes(self):
        # Should not raise for small file with large limit
        file_validator.validate_file_size(1024, 100)

    def test_oversized_raises(self):
        # 200MB file with 100MB limit should raise
        with pytest.raises(ValueError):
            file_validator.validate_file_size(200 * 1024 * 1024, 100)


class TestCompressibilityScore:
    """Tests for compressibility score calculation."""

    def setup_method(self):
        self.extractor = FileFeatureExtractor()

    def test_high_score_for_repetitive(self, sample_repetitive):
        features = self.extractor.extract(sample_repetitive)
        assert features["compressibility_score"] > 50

    def test_low_score_for_random(self, sample_random):
        features = self.extractor.extract(sample_random)
        assert features["compressibility_score"] < 50

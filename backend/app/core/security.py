"""File validation and security utilities."""

import os
import re

from backend.app.core.config import settings


class FileValidator:
    """Validates and sanitizes uploaded files."""

    def validate_file_size(self, size_bytes: int, max_mb: int) -> None:
        """Validate file size against maximum allowed.

        Args:
            size_bytes: Size of the file in bytes.
            max_mb: Maximum allowed size in megabytes.

        Raises:
            ValueError: If file size exceeds the limit.
        """
        max_bytes = max_mb * 1024 * 1024
        if size_bytes > max_bytes:
            raise ValueError(
                f"File size ({size_bytes} bytes) exceeds maximum allowed "
                f"({max_mb} MB / {max_bytes} bytes)"
            )

    def sanitize_filename(self, filename: str) -> str:
        """Sanitize a filename to prevent path traversal and special characters.

        Args:
            filename: Original filename from upload.

        Returns:
            Sanitized filename safe for filesystem use.
        """
        # Remove path separators
        filename = os.path.basename(filename)
        filename = filename.replace("\\", "").replace("/", "")

        # Replace special characters with underscore
        filename = re.sub(r'[^a-zA-Z0-9._\-]', '_', filename)

        # Limit length to 200 characters
        if len(filename) > 200:
            name, ext = os.path.splitext(filename)
            max_name_len = 200 - len(ext)
            filename = name[:max_name_len] + ext

        # Ensure non-empty filename
        if not filename or filename.startswith('.'):
            filename = "unnamed_file"

        return filename

    def validate_extension(self, filename: str) -> bool:
        """Check if file extension is in the allowed list.

        Args:
            filename: Filename to check.

        Returns:
            True if extension is allowed or no restrictions, False otherwise.
        """
        _, ext = os.path.splitext(filename)
        if not ext:
            return True
        return ext.lower() in settings.ALLOWED_EXTENSIONS

    def detect_file_type(self, data: bytes) -> str:
        """Detect file type using magic bytes.

        Args:
            data: Raw file bytes (at least first few bytes needed).

        Returns:
            Detected file type string.
        """
        if len(data) == 0:
            return "binary"

        # Check magic bytes
        if data[:4] == b'%PDF':
            return 'pdf'
        if data[:4] == b'\x89PNG':
            return 'png'
        if data[:3] == b'\xff\xd8\xff':
            return 'jpeg'
        if data[:4] == b'GIF8':
            return 'gif'
        if data[:4] == b'PK\x03\x04':
            return 'zip'
        if data[:2] == b'\x1f\x8b':
            return 'gzip'
        if data[:4] == b'\x7fELF':
            return 'elf'

        # Check printable ratio of first 512 bytes
        sample = data[:512]
        printable_count = sum(
            1 for b in sample if 32 <= b <= 126 or b in (9, 10, 13)
        )
        printable_ratio = printable_count / len(sample)

        if printable_ratio > 0.7:
            return 'text'

        return 'binary'


file_validator = FileValidator()

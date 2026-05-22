"""DEFLATE compression using Python's zlib module."""

import zlib

from .base import BaseCompressor


class DeflateCompressor(BaseCompressor):
    """Wrapper around zlib for DEFLATE compression."""

    @property
    def name(self) -> str:
        return "deflate"

    def compress(self, data: bytes) -> bytes:
        """Compress data using zlib DEFLATE at level 6."""
        if not data:
            return b""
        return zlib.compress(data, level=6)

    def decompress(self, data: bytes) -> bytes:
        """Decompress zlib DEFLATE data."""
        if not data:
            return b""
        return zlib.decompress(data)

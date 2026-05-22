"""Brotli compression using the brotli package."""

import brotli

from .base import BaseCompressor


class BrotliCompressor(BaseCompressor):
    """Wrapper around the brotli package."""

    @property
    def name(self) -> str:
        return "brotli"

    def compress(self, data: bytes) -> bytes:
        """Compress data using Brotli at quality 6."""
        if not data:
            return b""
        return brotli.compress(data, quality=6)

    def decompress(self, data: bytes) -> bytes:
        """Decompress Brotli data."""
        if not data:
            return b""
        return brotli.decompress(data)

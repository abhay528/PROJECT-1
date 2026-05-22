"""Zstandard compression using the zstandard package."""

import zstandard

from .base import BaseCompressor


class ZstdCompressor(BaseCompressor):
    """Wrapper around the zstandard package."""

    @property
    def name(self) -> str:
        return "zstd"

    def compress(self, data: bytes) -> bytes:
        """Compress data using Zstandard at level 3."""
        if not data:
            return b""
        return zstandard.ZstdCompressor(level=3).compress(data)

    def decompress(self, data: bytes) -> bytes:
        """Decompress Zstandard data."""
        if not data:
            return b""
        return zstandard.ZstdDecompressor().decompress(data)

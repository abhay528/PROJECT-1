"""LZMA compression using Python's lzma module."""

import lzma

from .base import BaseCompressor


class LZMACompressor(BaseCompressor):
    """Wrapper around Python's lzma module."""

    @property
    def name(self) -> str:
        return "lzma"

    def compress(self, data: bytes) -> bytes:
        """Compress data using LZMA."""
        if not data:
            return b""
        return lzma.compress(data)

    def decompress(self, data: bytes) -> bytes:
        """Decompress LZMA data."""
        if not data:
            return b""
        return lzma.decompress(data)

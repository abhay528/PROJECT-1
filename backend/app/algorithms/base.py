"""Abstract base class for all compression algorithms."""

import abc
import time


class BaseCompressor(abc.ABC):
    """Abstract base class that all compressors must inherit from."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Return the name of the compression algorithm."""
        ...

    @abc.abstractmethod
    def compress(self, data: bytes) -> bytes:
        """Compress the given data and return compressed bytes."""
        ...

    @abc.abstractmethod
    def decompress(self, data: bytes) -> bytes:
        """Decompress the given data and return original bytes."""
        ...

    def compress_with_stats(self, data: bytes) -> tuple:
        """Compress data and return (compressed_bytes, stats_dict).

        Stats include original_size, compressed_size, ratio, and time_ms.
        """
        start = time.perf_counter()
        compressed = self.compress(data)
        elapsed_ms = (time.perf_counter() - start) * 1000

        original_size = len(data)
        compressed_size = len(compressed)
        ratio = compressed_size / original_size if original_size > 0 else 0.0

        stats = {
            "original_size": original_size,
            "compressed_size": compressed_size,
            "ratio": ratio,
            "time_ms": elapsed_ms,
        }
        return compressed, stats

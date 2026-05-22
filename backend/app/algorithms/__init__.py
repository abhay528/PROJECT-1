"""Compression algorithms registry."""

from .base import BaseCompressor
from .brotli_comp import BrotliCompressor
from .deflate import DeflateCompressor
from .huffman import HuffmanCompressor
from .lzma_comp import LZMACompressor
from .lzw import LZWCompressor
from .zstd_comp import ZstdCompressor

ALGORITHM_REGISTRY: dict = {
    "huffman": HuffmanCompressor(),
    "lzw": LZWCompressor(),
    "deflate": DeflateCompressor(),
    "lzma": LZMACompressor(),
    "brotli": BrotliCompressor(),
    "zstd": ZstdCompressor(),
}

__all__ = [
    "BaseCompressor",
    "HuffmanCompressor",
    "LZWCompressor",
    "DeflateCompressor",
    "LZMACompressor",
    "BrotliCompressor",
    "ZstdCompressor",
    "ALGORITHM_REGISTRY",
]

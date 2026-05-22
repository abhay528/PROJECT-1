"""Full custom Huffman coding compression implementation."""

import heapq
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .base import BaseCompressor


@dataclass(order=False)
class HuffmanNode:
    """A node in the Huffman tree."""

    freq: int
    char: Optional[int] = None
    left: Optional["HuffmanNode"] = field(default=None, repr=False)
    right: Optional["HuffmanNode"] = field(default=None, repr=False)

    def __lt__(self, other: "HuffmanNode") -> bool:
        return self.freq < other.freq

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HuffmanNode):
            return NotImplemented
        return self.freq == other.freq

    def __le__(self, other: "HuffmanNode") -> bool:
        return self.freq <= other.freq


class HuffmanCompressor(BaseCompressor):
    """Huffman coding compressor with full custom implementation."""

    @property
    def name(self) -> str:
        return "huffman"

    def compress(self, data: bytes) -> bytes:
        """Compress data using Huffman coding.

        Format:
        - [4 bytes]: codebook JSON length (big-endian)
        - [N bytes]: codebook JSON (maps bit-string -> byte value)
        - [1 byte]: padding bits count
        - [remaining]: compressed bit data packed into bytes
        """
        if not data:
            return b""

        freq = Counter(data)

        # Edge case: single unique byte
        if len(freq) == 1:
            byte_val = list(freq.keys())[0]
            count = freq[byte_val]
            # Special format: 0xFFFFFFFF marker + 1 byte value + 4 bytes count
            return (
                b"\xff\xff\xff\xff"
                + bytes([byte_val])
                + count.to_bytes(4, "big")
            )

        # Build min-heap of HuffmanNodes
        heap = [HuffmanNode(freq=f, char=byte_val) for byte_val, f in freq.items()]
        heapq.heapify(heap)

        # Build Huffman tree
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            parent = HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, parent)

        root = heap[0]

        # Generate codebook by traversing tree
        codebook = {}
        self._build_codebook(root, "", codebook)

        # Encode data as bitstring
        bits = "".join(codebook[b] for b in data)

        # Pack bits into bytes
        padding = (8 - len(bits) % 8) % 8
        bits += "0" * padding
        compressed_bytes = bytearray()
        for i in range(0, len(bits), 8):
            compressed_bytes.append(int(bits[i : i + 8], 2))

        # Serialize codebook as JSON: {bit_string: byte_value}
        # We store reverse codebook for easier deserialization
        codebook_json = json.dumps(
            {bit_str: byte_val for byte_val, bit_str in codebook.items()}
        ).encode("utf-8")

        # Build output
        codebook_len = len(codebook_json).to_bytes(4, "big")
        return codebook_len + codebook_json + bytes([padding]) + bytes(compressed_bytes)

    def decompress(self, data: bytes) -> bytes:
        """Decompress Huffman-coded data."""
        if not data:
            return b""

        # Check for single-byte edge case marker
        if data[:4] == b"\xff\xff\xff\xff":
            byte_val = data[4]
            count = int.from_bytes(data[5:9], "big")
            return bytes([byte_val]) * count

        # Read codebook length
        codebook_len = int.from_bytes(data[:4], "big")
        offset = 4

        # Read codebook JSON
        codebook_json = data[offset : offset + codebook_len].decode("utf-8")
        offset += codebook_len

        # Rebuild reverse codebook: bit_string -> byte_value
        reverse_codebook = {
            bit_str: int(byte_val)
            for bit_str, byte_val in json.loads(codebook_json).items()
        }

        # Read padding count
        padding = data[offset]
        offset += 1

        # Read compressed data and convert to bit string
        compressed_bytes = data[offset:]
        bits = "".join(format(byte, "08b") for byte in compressed_bytes)

        # Remove padding bits
        if padding > 0:
            bits = bits[:-padding]

        # Decode bits using reverse codebook
        result = bytearray()
        current = ""
        for bit in bits:
            current += bit
            if current in reverse_codebook:
                result.append(reverse_codebook[current])
                current = ""

        return bytes(result)

    def _build_codebook(
        self, node: Optional[HuffmanNode], prefix: str, codebook: dict
    ) -> None:
        """Recursively build the codebook from the Huffman tree."""
        if node is None:
            return
        if node.char is not None:
            codebook[node.char] = prefix if prefix else "0"
            return
        self._build_codebook(node.left, prefix + "0", codebook)
        self._build_codebook(node.right, prefix + "1", codebook)

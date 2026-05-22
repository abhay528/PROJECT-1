"""Full custom LZW (Lempel-Ziv-Welch) compression implementation."""

from .base import BaseCompressor


class LZWCompressor(BaseCompressor):
    """LZW compressor with variable-width codes."""

    @property
    def name(self) -> str:
        return "lzw"

    def compress(self, data: bytes) -> bytes:
        """Compress data using LZW with variable-width codes.

        Format:
        - [4 bytes]: original data length (big-endian)
        - [4 bytes]: total number of bits in compressed stream (big-endian)
        - [remaining]: variable-width codes packed into bytes
        """
        if not data:
            return b""

        # Initialize dictionary with all single-byte entries
        dictionary = {bytes([i]): i for i in range(256)}
        next_code = 256
        max_bits = 16  # Maximum code width
        current_bits = 9  # Start at 9 bits

        codes = []
        current_seq = bytes([data[0]])

        for i in range(1, len(data)):
            byte = data[i]
            new_seq = current_seq + bytes([byte])
            if new_seq in dictionary:
                current_seq = new_seq
            else:
                codes.append(dictionary[current_seq])
                # Add new entry to dictionary if we haven't hit max
                if next_code < (1 << max_bits):
                    dictionary[new_seq] = next_code
                    next_code += 1
                current_seq = bytes([byte])

        # Output the code for the last sequence
        codes.append(dictionary[current_seq])

        # Pack codes into bytes using variable-width encoding
        bit_buffer = 0
        bits_in_buffer = 0
        compressed = bytearray()
        total_bits = 0

        # Reset for encoding pass
        current_bits = 9
        next_code_threshold = 256  # Track when to increase bit width

        for i, code in enumerate(codes):
            bit_buffer = (bit_buffer << current_bits) | code
            bits_in_buffer += current_bits
            total_bits += current_bits

            while bits_in_buffer >= 8:
                bits_in_buffer -= 8
                compressed.append((bit_buffer >> bits_in_buffer) & 0xFF)

            # After outputting a code, check if we need to increase bit width
            # next_code_threshold tracks the number of entries added so far
            next_code_threshold += 1
            # The dictionary size at this point is 256 + (i+1) entries
            # (since we add one entry per code output, except possibly the last)
            dict_size = 256 + i + 1
            if dict_size >= (1 << current_bits) and current_bits < max_bits:
                current_bits += 1

        # Flush remaining bits
        if bits_in_buffer > 0:
            bit_buffer <<= 8 - bits_in_buffer
            compressed.append((bit_buffer >> bits_in_buffer) & 0xFF if bits_in_buffer == 8 else (bit_buffer & 0xFF))

        # Build header
        original_len = len(data).to_bytes(4, "big")
        total_bits_bytes = total_bits.to_bytes(4, "big")

        return original_len + total_bits_bytes + bytes(compressed)

    def decompress(self, data: bytes) -> bytes:
        """Decompress LZW-encoded data."""
        if not data:
            return b""

        # Read header
        original_len = int.from_bytes(data[:4], "big")
        total_bits = int.from_bytes(data[4:8], "big")
        compressed = data[8:]

        # Convert compressed bytes to a bit stream
        bit_buffer = 0
        for byte in compressed:
            bit_buffer = (bit_buffer << 8) | byte
        total_available_bits = len(compressed) * 8

        # Read codes from bit stream
        current_bits = 9
        max_bits = 16
        codes = []
        bits_read = 0
        bit_position = total_available_bits - total_bits  # offset from left

        # Re-read codes using proper bit extraction
        # We need to read from the MSB side
        codes = self._extract_codes(compressed, total_bits, original_len)

        # Decode using LZW decoder
        if not codes:
            return b""

        # Initialize decoder dictionary
        dictionary = {i: bytes([i]) for i in range(256)}
        next_code = 256

        result = bytearray()
        previous = dictionary[codes[0]]
        result.extend(previous)

        current_bits = 9

        for i in range(1, len(codes)):
            code = codes[i]
            if code in dictionary:
                entry = dictionary[code]
            elif code == next_code:
                # Special case: code not yet in dictionary
                entry = previous + bytes([previous[0]])
            else:
                raise ValueError(f"Invalid LZW code: {code}")

            result.extend(entry)

            # Add new dictionary entry
            if next_code < (1 << max_bits):
                dictionary[next_code] = previous + bytes([entry[0]])
                next_code += 1

            previous = entry

        return bytes(result[:original_len])

    def _extract_codes(self, compressed: bytes, total_bits: int, original_len: int) -> list:
        """Extract variable-width codes from the compressed bit stream."""
        codes = []
        current_bits = 9
        max_bits = 16
        bits_read = 0

        # Build a large integer from all compressed bytes
        bit_stream = 0
        for byte in compressed:
            bit_stream = (bit_stream << 8) | byte
        stream_len = len(compressed) * 8

        while bits_read + current_bits <= total_bits:
            # Extract current_bits from position bits_read
            shift = stream_len - bits_read - current_bits
            if shift < 0:
                break
            code = (bit_stream >> shift) & ((1 << current_bits) - 1)
            codes.append(code)
            bits_read += current_bits

            # After reading a code, the dictionary grows by 1
            # Dictionary size is 256 + number of codes read so far
            # (decoder adds an entry for each code after the first)
            dict_size = 256 + len(codes)
            if dict_size >= (1 << current_bits) and current_bits < max_bits:
                current_bits += 1

        return codes

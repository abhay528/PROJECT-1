"""File handling service for uploads and temporary storage."""

from pathlib import Path

import aiofiles


class FileService:
    """Handles file I/O operations for uploaded and compressed files."""

    def __init__(self, upload_dir: str = "./uploads"):
        self.upload_dir = Path(upload_dir)

    async def save_temp_file(self, data: bytes, filename: str) -> Path:
        """Save data to a temporary file in the upload directory.

        Args:
            data: Raw bytes to save.
            filename: Name for the file.

        Returns:
            Path to the saved file.
        """
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.upload_dir / filename
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(data)
        return file_path

    async def read_file(self, path: Path) -> bytes:
        """Read file contents from disk.

        Args:
            path: Path to the file.

        Returns:
            Raw bytes of the file.
        """
        async with aiofiles.open(path, "rb") as f:
            return await f.read()

    def cleanup_file(self, path: Path) -> None:
        """Remove a file if it exists.

        Args:
            path: Path to the file to remove.
        """
        if path.exists():
            path.unlink()

    def get_download_filename(self, original: str, algorithm: str) -> str:
        """Generate a download filename for compressed output.

        Args:
            original: Original filename.
            algorithm: Compression algorithm used.

        Returns:
            Filename with algorithm and .compressed extension.
        """
        stem = Path(original).stem
        return f"{stem}.{algorithm}.compressed"

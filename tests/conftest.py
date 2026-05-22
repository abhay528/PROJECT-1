import sys
import os
import pytest

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from backend.app.main import app


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def sample_text():
    """Sample text data for testing."""
    return b"Hello, World! This is a test file for compression. " * 100


@pytest.fixture
def sample_binary():
    """Sample binary data."""
    return bytes(range(256)) * 20


@pytest.fixture
def sample_repetitive():
    """Highly repetitive data (should compress well)."""
    return b"AAAAAAA" * 1000


@pytest.fixture
def sample_random():
    """High-entropy random-like data."""
    import hashlib
    return hashlib.sha256(b"seed").digest() * 100

# AI-Based Intelligent File Compression System

A machine learning-powered file compression system that automatically selects the optimal compression algorithm based on intelligent file analysis.

---

## Project Overview

This system combines data structure and algorithm (DSA) implementations with machine learning to provide intelligent, automated file compression. Instead of requiring users to manually choose a compression algorithm, the system analyzes file characteristics and predicts the best algorithm using a trained RandomForest model.

**Key Features:**

- Intelligent algorithm selection via ML (RandomForest classifier)
- 6 compression algorithms including 2 custom DSA implementations (Huffman coding and LZW)
- Real-time file analysis (entropy calculation, compressibility scoring, type detection)
- Beautiful web interface with drag-and-drop upload and dark mode
- Comprehensive REST API with detailed compression statistics
- Production-quality architecture with input validation and security measures

---

## Architecture

```
Client (Browser)
    |
    v
FastAPI Server
    |
    +--- File Validator (size, type, sanitization)
    |
    +--- Feature Extractor (entropy, byte distribution, ratios)
    |
    +--- ML Predictor (RandomForest model)
    |
    +--- Algorithm Engine
    |       |--- Huffman (custom DSA)
    |       |--- LZW (custom DSA)
    |       |--- DEFLATE (zlib)
    |       |--- LZMA
    |       |--- Brotli
    |       +--- Zstandard
    |
    v
Compressed Output + Statistics
```

**Data Flow:**

1. User uploads a file through the web interface or API
2. The server validates the file (size limits, filename sanitization)
3. The Feature Extractor computes 22 statistical features from the raw bytes
4. The ML Predictor feeds these features to the trained RandomForest model
5. The predicted best algorithm compresses the file
6. The compressed output and detailed statistics are returned to the client

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend Framework | FastAPI | High-performance async web framework |
| ML Library | scikit-learn | RandomForest model training and prediction |
| Numerical Computing | NumPy | Feature extraction and array operations |
| Brotli Compression | brotli | Google's Brotli compression algorithm |
| Zstandard Compression | zstandard | Facebook's Zstandard compression |
| Data Validation | Pydantic v2 | Request/response schema validation |
| ASGI Server | uvicorn | Production ASGI server |
| Testing | pytest + httpx | Unit and integration testing |
| Frontend | Vanilla JS + CSS | Single-page application (no build step) |
| Python | 3.9+ | Runtime environment |

---

## Folder Structure

```
PROJECT-1/
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py                  # FastAPI app entry point
│       ├── algorithms/
│       │   ├── __init__.py
│       │   ├── base.py             # Abstract base class for algorithms
│       │   ├── huffman.py          # Custom Huffman coding (DSA)
│       │   ├── lzw.py             # Custom LZW compression (DSA)
│       │   ├── deflate.py         # DEFLATE via zlib
│       │   ├── lzma_comp.py       # LZMA compression
│       │   ├── brotli_comp.py     # Brotli compression
│       │   └── zstd_comp.py       # Zstandard compression
│       ├── api/
│       │   ├── __init__.py
│       │   └── routes/
│       │       ├── __init__.py
│       │       ├── analyze.py     # POST /api/analyze endpoint
│       │       └── compress.py    # POST /api/compress endpoint
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py          # App settings (env-based)
│       │   └── security.py        # File validation and sanitization
│       ├── ml/
│       │   ├── __init__.py
│       │   ├── feature_extractor.py  # 22-feature extraction
│       │   ├── predictor.py          # ML model inference
│       │   ├── trainer.py            # Model training logic
│       │   └── model/
│       │       ├── compressor_model.joblib    # Trained model file
│       │       └── compressor_features.json   # Feature metadata
│       ├── models/
│       │   ├── __init__.py
│       │   └── schemas.py         # Pydantic v2 request/response models
│       └── services/
│           ├── __init__.py
│           ├── compression_service.py  # Orchestrates analysis + compression
│           └── file_service.py         # File I/O utilities
├── frontend/
│   ├── index.html                 # Main HTML page
│   ├── style.css                  # Styles with dark mode support
│   └── app.js                     # Frontend JavaScript logic
├── scripts/
│   └── train_model.py            # ML model training script
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Shared pytest fixtures
│   ├── test_algorithms.py        # Algorithm unit tests
│   ├── test_api.py               # API integration tests
│   ├── test_file_analysis.py     # Feature extraction tests
│   └── test_ml.py                # ML model tests
├── .env.example                   # Environment variable template
├── .gitignore
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Prerequisites

- **Python 3.9 or higher**
- **pip** (Python package manager)

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd PROJECT-1

# Install Python dependencies
pip install -r requirements.txt

# Train the ML model (generates compressor_model.joblib)
python scripts/train_model.py
```

The `train_model.py` script generates synthetic training data across 8 file categories, trains the RandomForest classifier, and saves the model to `backend/app/ml/model/compressor_model.joblib`.

---

## How to Run

```bash
# Start the development server
uvicorn backend.app.main:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser to access the web interface.

The API documentation (Swagger UI) is available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## API Documentation

### GET /api/health

Health check endpoint to verify the server is running.

**Example Request:**

```bash
curl http://localhost:8000/api/health
```

**Example Response:**

```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

---

### POST /api/analyze

Analyze a file and predict the best compression algorithm without compressing it.

**Request:** Multipart form data with a `file` field.

**Example Request:**

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@document.txt"
```

**Example Response:**

```json
{
  "filename": "document.txt",
  "file_type": "text",
  "file_size": 15234,
  "shannon_entropy": 4.52,
  "compressibility_score": 43.5,
  "printable_char_ratio": 0.98,
  "null_byte_ratio": 0.0,
  "unique_byte_count": 72,
  "predicted_algorithm": "brotli",
  "confidence": 0.87,
  "algorithm_probabilities": {
    "huffman": 0.05,
    "lzw": 0.08,
    "deflate": 0.12,
    "lzma": 0.15,
    "brotli": 0.87,
    "zstandard": 0.10
  },
  "entropy_level": "medium",
  "is_compressible": true
}
```

---

### POST /api/compress

Compress a file using either the ML-predicted algorithm or a manually specified one.

**Request:** Multipart form data with:
- `file` (required): The file to compress
- `algorithm` (optional): Algorithm name to override ML prediction. Options: `huffman`, `lzw`, `deflate`, `lzma`, `brotli`, `zstandard`

**Response:** Binary file download with `X-Compression-Stats` header containing JSON statistics.

**Example Request (auto-select):**

```bash
curl -X POST http://localhost:8000/api/compress \
  -F "file=@document.txt" \
  -o compressed_output.bin -D -
```

**Example Request (manual algorithm):**

```bash
curl -X POST http://localhost:8000/api/compress \
  -F "file=@document.txt" \
  -F "algorithm=brotli" \
  -o compressed_output.bin -D -
```

**X-Compression-Stats Header Example:**

```json
{
  "original_size": 15234,
  "compressed_size": 8921,
  "compression_ratio": 1.71,
  "space_saved_bytes": 6313,
  "space_saved_percent": 41.44,
  "algorithm_used": "brotli",
  "time_taken_ms": 12.5,
  "predicted_algorithm": "brotli",
  "confidence": 0.87
}
```

---

## Frontend Usage

The web interface provides a user-friendly way to interact with the compression system:

- **Drag-and-Drop Upload**: Drag files directly onto the upload area or click to browse
- **Automatic Analysis**: Files are automatically analyzed upon upload, showing entropy, compressibility, and the predicted best algorithm
- **Algorithm Selection**: Choose to use the ML-predicted algorithm or manually select one
- **Compress Button**: One-click compression with real-time progress indication
- **Download Results**: Compressed files are automatically downloaded with appropriate filenames
- **Dark Mode Toggle**: Switch between light and dark themes for comfortable viewing
- **Statistics Display**: View detailed compression statistics including ratio, space saved, and time taken

---

## Testing

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Run specific test files:

```bash
# Test compression algorithms
python -m pytest tests/test_algorithms.py -v

# Test API endpoints
python -m pytest tests/test_api.py -v

# Test file analysis and feature extraction
python -m pytest tests/test_file_analysis.py -v

# Test ML model training and prediction
python -m pytest tests/test_ml.py -v
```

**Test Coverage:**

| Test File | Coverage |
|-----------|----------|
| `test_algorithms.py` | All 6 compression algorithms (compress/decompress), edge cases, empty data handling |
| `test_api.py` | API endpoints (health, analyze, compress), error handling, file size limits |
| `test_file_analysis.py` | Feature extraction, entropy calculation, byte distribution analysis |
| `test_ml.py` | Model training, prediction accuracy, feature vector generation |

---

## Configuration

Environment variables can be set in a `.env` file at the project root. See `.env.example` for a template.

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_FILE_SIZE_MB` | `50` | Maximum upload file size in megabytes |
| `UPLOAD_DIR` | `./uploads` | Temporary upload directory for file processing |
| `MODEL_PATH` | `./backend/app/ml/model/compressor_model.joblib` | Path to the trained ML model file |
| `DEBUG` | `false` | Enable debug mode with verbose logging |

---

## DSA Algorithms Explained

### Custom Huffman Coding

The Huffman coding implementation follows the classic greedy algorithm approach:

1. **Frequency Analysis**: Count the occurrence of each byte in the input data
2. **Min-Heap Tree Construction**: Build a priority queue (min-heap) where each node represents a byte and its frequency. Repeatedly extract the two lowest-frequency nodes, combine them into a parent node, and reinsert
3. **Prefix-Free Code Generation**: Traverse the constructed binary tree to assign variable-length codes - left edges represent 0, right edges represent 1. No code is a prefix of another (prefix-free property)
4. **Encoding**: Replace each byte with its assigned code and pack bits into output bytes
5. **Decoding**: Use the stored tree structure to traverse bit-by-bit and recover original bytes

This ensures optimal prefix-free encoding where frequent bytes get shorter codes, reducing overall size.

### Custom LZW (Lempel-Ziv-Welch)

The LZW implementation uses dictionary-based compression:

1. **Dictionary Initialization**: Start with a dictionary containing all single-byte entries (codes 0-255)
2. **Encoding Loop**: Read input bytes, building the longest string that exists in the dictionary. Output the code for the found string, then add the string plus the next byte as a new dictionary entry
3. **Variable-Width Codes**: As the dictionary grows, code width increases from 9 bits up to a maximum (typically 16 bits), allowing efficient representation
4. **Adaptive Dictionary Growth**: The dictionary adapts to patterns in the input data, capturing repeated sequences with single codes
5. **Decoding**: Reconstruct the dictionary in lockstep with the encoder, converting codes back to byte sequences

LZW excels at data with repeated patterns and is the basis for formats like GIF and early ZIP.

---

## ML Model Details

### Features Used (22 total)

The model uses 22 features extracted from raw file bytes:

**6 Scalar Features:**
- `shannon_entropy` - Information entropy (0-8 bits per byte)
- `log_file_size` - Log10 of file size (captures size influence)
- `null_byte_ratio` - Proportion of null (0x00) bytes
- `printable_char_ratio` - Proportion of ASCII printable characters (32-126)
- `unique_byte_count` - Number of distinct byte values (normalized by 256)
- `compressibility_score` - Derived from entropy: (8 - entropy) / 8 * 100

**16 Frequency Features:**
- `top_16_byte_freqs` - The 16 highest byte frequencies (sorted descending)

### Training Approach

The model is trained on synthetically generated data:

1. **Synthetic Data Generation**: Create sample data for 8 file categories (text, binary, mixed, repetitive, random, structured, sparse, and natural language)
2. **Multi-Algorithm Compression**: Each sample is compressed with all 6 algorithms
3. **Label Assignment**: The algorithm achieving the best compression ratio is labeled as the target
4. **Model Training**: A RandomForest classifier with 100 estimators learns the mapping from features to optimal algorithm

### Model Architecture

- **Algorithm**: RandomForest Classifier
- **Estimators**: 100 decision trees
- **Input**: 22-dimensional feature vector
- **Output**: Predicted algorithm class + probability distribution across all 6 algorithms
- **Serialization**: joblib format for fast loading

---

## Optimization Suggestions

For production deployment, consider the following optimizations:

- **Add Redis caching** for repeated file compressions - hash file content and cache results to avoid recompression of identical files
- **Use asyncio with ThreadPoolExecutor** for parallel algorithm comparison - compress with multiple algorithms simultaneously and return the best result
- **Implement streaming compression** for large files - process data in chunks instead of loading entire files into memory
- **Add worker queue (Celery)** for batch processing - offload compression tasks to background workers for better API responsiveness
- **Profile and optimize custom Huffman/LZW** for large files - identify bottlenecks in tree construction and dictionary management
- **Add compression level tuning** per algorithm - expose compression level parameters (e.g., Brotli quality 0-11, Zstandard levels 1-22) for user control over speed vs. ratio tradeoff

---

## Future Improvements

Planned features and enhancements for future development:

- **Multi-file batch compression and archive support** - compress multiple files at once and produce archive formats (ZIP, TAR)
- **Real-time model retraining** on actual compression results - improve predictions by learning from real-world compression outcomes
- **Compression comparison dashboard** - visual charts showing how each algorithm performs on the uploaded file
- **CLI tool for command-line usage** - a standalone command-line interface for scripting and automation
- **WebSocket progress updates** for large files - real-time progress bars during compression of large files
- **Plugin system for additional algorithms** - allow third-party algorithms to be registered dynamically
- **File decompression endpoint** - allow decompression of previously compressed files
- **User accounts and compression history** - track compression history and provide analytics per user
- **Docker containerization** - provide Dockerfile and docker-compose for easy deployment
- **CI/CD pipeline** - automated testing and deployment with GitHub Actions

---

## License

This project is provided for educational and demonstration purposes.

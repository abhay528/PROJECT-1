"""Model training for compression algorithm prediction using synthetic data."""

import os
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib


class ModelTrainer:
    """Trains a RandomForestClassifier on synthetic data to predict best compression algorithm."""

    ALGORITHMS = ['huffman', 'lzw', 'deflate', 'lzma', 'brotli', 'zstd']

    FEATURE_NAMES = [
        'shannon_entropy',
        'log_file_size',
        'null_byte_ratio',
        'printable_char_ratio',
        'unique_byte_count_normalized',
        'compressibility_score_normalized',
    ] + [f'top_byte_freq_{i}' for i in range(16)]

    def generate_training_data(self, samples_per_category=300) -> tuple:
        """Generate synthetic feature vectors representing different file types.

        Each sample is a 22-dimensional feature vector with a corresponding label.

        Args:
            samples_per_category: Number of samples to generate per file category.

        Returns:
            Tuple of (X, y) where X is (n_samples, 22) array and y is (n_samples,) array of labels.
        """
        X_all = []
        y_all = []

        rng = np.random.RandomState(42)

        categories = [
            self._generate_text_samples,
            self._generate_source_code_samples,
            self._generate_highly_repetitive_samples,
            self._generate_extreme_repetitive_samples,
            self._generate_structured_binary_samples,
            self._generate_log_file_samples,
            self._generate_already_compressed_samples,
            self._generate_medium_binary_samples,
            self._generate_small_file_samples,
        ]

        for generator in categories:
            X_cat, y_cat = generator(samples_per_category, rng)
            X_all.append(X_cat)
            y_all.extend(y_cat)

        X = np.vstack(X_all)
        y = np.array(y_all)

        return X, y

    def _make_feature_vector(self, entropy, log_size, null_ratio, printable_ratio,
                             unique_count, rng, noise_scale=0.02):
        """Build a 22-feature vector from high-level characteristics."""
        # Clamp values
        entropy = np.clip(entropy, 0, 8)
        null_ratio = np.clip(null_ratio, 0, 1)
        printable_ratio = np.clip(printable_ratio, 0, 1)
        unique_count = np.clip(unique_count, 1, 256)

        compressibility = (8.0 - entropy) / 8.0

        # Generate realistic top-16 byte frequencies based on entropy
        # Lower entropy means more skewed distribution
        if entropy < 2.0:
            # Very skewed - a few bytes dominate
            top_freqs = np.sort(rng.exponential(0.3, 16))[::-1]
            top_freqs[0] = rng.uniform(0.3, 0.7)
            top_freqs[1] = rng.uniform(0.1, 0.3)
        elif entropy < 5.0:
            # Moderately skewed
            top_freqs = np.sort(rng.exponential(0.05, 16))[::-1]
            top_freqs[0] = rng.uniform(0.05, 0.15)
        else:
            # Fairly uniform distribution
            base = 1.0 / unique_count if unique_count > 0 else 1.0 / 256
            top_freqs = np.sort(rng.uniform(base * 0.5, base * 2.0, 16))[::-1]

        # Normalize top freqs so they don't exceed 1
        top_freqs = np.clip(top_freqs, 0, 1)

        # Build the 22-feature vector
        vector = np.array([
            entropy,
            log_size,
            null_ratio,
            printable_ratio,
            unique_count / 256.0,
            compressibility,
        ] + list(top_freqs))

        # Add gaussian noise
        noise = rng.normal(0, noise_scale, 22)
        noise[0] *= 0.1  # Less noise on entropy
        vector += noise

        # Clamp all values to valid ranges
        vector[0] = np.clip(vector[0], 0, 8)       # entropy
        vector[1] = np.clip(vector[1], 0, 10)      # log_size
        vector[2] = np.clip(vector[2], 0, 1)       # null_ratio
        vector[3] = np.clip(vector[3], 0, 1)       # printable_ratio
        vector[4] = np.clip(vector[4], 0, 1)       # unique_count_norm
        vector[5] = np.clip(vector[5], 0, 1)       # compressibility
        vector[6:] = np.clip(vector[6:], 0, 1)     # top byte freqs

        return vector

    def _generate_text_samples(self, n, rng):
        """Text/document files - best compressed by brotli."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(3.5, 5.0)
            log_size = rng.uniform(3.0, 6.0)
            null_ratio = rng.uniform(0, 0.01)
            printable_ratio = rng.uniform(0.85, 0.99)
            unique_count = rng.randint(40, 80)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['brotli'] * n

    def _generate_source_code_samples(self, n, rng):
        """Source code files - best compressed by brotli."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(4.0, 5.5)
            log_size = rng.uniform(2.5, 5.5)
            null_ratio = rng.uniform(0, 0.005)
            printable_ratio = rng.uniform(0.90, 0.99)
            unique_count = rng.randint(50, 90)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['brotli'] * n

    def _generate_highly_repetitive_samples(self, n, rng):
        """Highly repetitive data - split between huffman and lzw."""
        X = []
        labels = []
        for i in range(n):
            entropy = rng.uniform(0.5, 2.5)
            log_size = rng.uniform(2.0, 6.0)
            null_ratio = rng.uniform(0, 0.2)
            printable_ratio = rng.uniform(0.1, 0.8)
            unique_count = rng.randint(2, 30)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
            # Split between huffman (very skewed) and lzw (repeated patterns)
            if entropy < 1.5:
                labels.append('huffman')
            else:
                labels.append('lzw')
        return np.array(X), labels

    def _generate_extreme_repetitive_samples(self, n, rng):
        """Extreme repetitive data (single-byte or near-single-byte files) - huffman or lzw.

        Covers the gap where entropy is near 0.0 with high printable ratio,
        representing files like repeated ASCII characters (e.g., 'AAAA...').
        """
        X = []
        labels = []
        for i in range(n):
            # Very low entropy: 0.0 to 0.5
            entropy = rng.uniform(0.0, 0.5)
            log_size = rng.uniform(2.0, 7.0)  # Cover both small and large files
            null_ratio = rng.uniform(0, 0.05)
            # High printable ratio - repeated ASCII characters
            printable_ratio = rng.uniform(0.8, 1.0)
            unique_count = rng.randint(1, 5)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
            # Near-zero entropy with very few unique bytes -> huffman
            if unique_count <= 2:
                labels.append('huffman')
            else:
                labels.append('lzw')
        return np.array(X), labels

    def _generate_structured_binary_samples(self, n, rng):
        """Structured binary (images, executables) - best compressed by lzma or deflate."""
        X = []
        labels = []
        for i in range(n):
            entropy = rng.uniform(5.5, 7.2)
            log_size = rng.uniform(4.0, 7.0)
            null_ratio = rng.uniform(0.02, 0.1)
            printable_ratio = rng.uniform(0.2, 0.5)
            unique_count = rng.randint(150, 240)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
            # Larger files benefit from lzma, smaller from deflate
            if log_size > 5.5:
                labels.append('lzma')
            else:
                labels.append('deflate')
        return np.array(X), labels

    def _generate_log_file_samples(self, n, rng):
        """Log files - best compressed by zstd (fast, good ratio)."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(4.0, 5.0)
            log_size = rng.uniform(4.0, 7.0)
            null_ratio = rng.uniform(0, 0.005)
            printable_ratio = rng.uniform(0.90, 0.99)
            unique_count = rng.randint(40, 70)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['zstd'] * n

    def _generate_already_compressed_samples(self, n, rng):
        """Already compressed/random data - best handled by zstd (minimal expansion)."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(7.5, 8.0)
            log_size = rng.uniform(3.0, 7.0)
            null_ratio = rng.uniform(0.003, 0.005)
            printable_ratio = rng.uniform(0.3, 0.5)
            unique_count = rng.randint(240, 256)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['zstd'] * n

    def _generate_medium_binary_samples(self, n, rng):
        """Medium entropy binary data - best compressed by lzma."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(5.0, 6.5)
            log_size = rng.uniform(3.5, 6.5)
            null_ratio = rng.uniform(0.01, 0.05)
            printable_ratio = rng.uniform(0.3, 0.7)
            unique_count = rng.randint(100, 200)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['lzma'] * n

    def _generate_small_file_samples(self, n, rng):
        """Small files - best compressed by deflate (low overhead)."""
        X = []
        for _ in range(n):
            entropy = rng.uniform(2.0, 6.0)
            log_size = rng.uniform(1.0, 3.0)
            null_ratio = rng.uniform(0, 0.05)
            printable_ratio = rng.uniform(0.3, 0.9)
            unique_count = rng.randint(10, 150)
            vector = self._make_feature_vector(
                entropy, log_size, null_ratio, printable_ratio, unique_count, rng
            )
            X.append(vector)
        return np.array(X), ['deflate'] * n

    def train(self, output_dir: str = None) -> dict:
        """Train RandomForestClassifier and save to disk.

        Args:
            output_dir: Directory to save model. Defaults to backend/app/ml/model/.

        Returns:
            Dictionary with accuracy metrics and model path.
        """
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'model'
            )

        os.makedirs(output_dir, exist_ok=True)

        # Generate training data
        X, y = self.generate_training_data()

        # Split for evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Save model
        model_path = os.path.join(output_dir, 'compressor_model.joblib')
        joblib.dump(model, model_path)

        # Save feature names
        features_path = os.path.join(output_dir, 'compressor_features.json')
        with open(features_path, 'w') as f:
            json.dump(self.FEATURE_NAMES, f, indent=2)

        return {
            'accuracy': accuracy,
            'model_path': model_path,
            'features_path': features_path,
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
        }

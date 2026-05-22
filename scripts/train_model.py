#!/usr/bin/env python3
"""Standalone script to train and save the ML model for compression prediction."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.app.ml.trainer import ModelTrainer


def main():
    print("Training compression algorithm prediction model...")
    trainer = ModelTrainer()
    metrics = trainer.train()
    print(f"Model trained successfully!")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Model saved to: {metrics['model_path']}")


if __name__ == '__main__':
    main()

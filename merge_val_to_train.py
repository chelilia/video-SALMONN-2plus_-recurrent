#!/usr/bin/env python3
"""Merge validation set into training set.

This script reads train.json and val.json, merges them into a single train.json,
and optionally shuffles the combined data.

Example usage:
    python merge_val_to_train.py \
        --train-json ./data/audio_alignment/train.json \
        --val-json ./data/audio_alignment/val.json \
        --output-json ./data/audio_alignment/train_merged.json \
        --shuffle \
        --seed 42
"""

import argparse
import json
import random
import sys
from pathlib import Path
from tqdm import tqdm


def merge_datasets(train_json: Path, val_json: Path, output_json: Path, shuffle: bool = True, seed: int = 42):
    """Merge validation set into training set.
    
    Args:
        train_json: Path to training JSON file.
        val_json: Path to validation JSON file.
        output_json: Path to output merged JSON file.
        shuffle: Whether to shuffle the merged data.
        seed: Random seed for shuffling.
    """
    if not train_json.exists():
        print(f"Error: Training file does not exist: {train_json}")
        sys.exit(1)
    
    if not val_json.exists():
        print(f"Error: Validation file does not exist: {val_json}")
        sys.exit(1)
    
    # Read training set
    print(f"Reading training set: {train_json}")
    with open(train_json, 'r', encoding='utf-8') as fin:
        train_data = json.load(fin)
    
    if not isinstance(train_data, list):
        print("Error: Training JSON file should contain a list of entries.")
        sys.exit(1)
    
    print(f"  Training samples: {len(train_data)}")
    
    # Read validation set
    print(f"Reading validation set: {val_json}")
    with open(val_json, 'r', encoding='utf-8') as fin:
        val_data = json.load(fin)
    
    if not isinstance(val_data, list):
        print("Error: Validation JSON file should contain a list of entries.")
        sys.exit(1)
    
    print(f"  Validation samples: {len(val_data)}")
    
    # Merge datasets
    print("Merging datasets...")
    merged_data = train_data + val_data
    print(f"  Total samples after merge: {len(merged_data)}")
    
    # Shuffle if requested
    if shuffle:
        print(f"Shuffling merged data (seed={seed})...")
        rng = random.Random(seed)
        rng.shuffle(merged_data)
    
    # Write output
    print(f"Writing merged dataset to: {output_json}")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as fout:
        json.dump(merged_data, fout, ensure_ascii=False, indent=2)
    
    print(f"\nMerge complete!")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")
    print(f"  Total merged samples: {len(merged_data)}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge validation set into training set."
    )
    parser.add_argument(
        "--train-json",
        type=Path,
        required=True,
        help="Path to training JSON file."
    )
    parser.add_argument(
        "--val-json",
        type=Path,
        required=True,
        help="Path to validation JSON file."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path to output merged JSON file."
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle the merged dataset."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42)."
    )
    
    args = parser.parse_args()
    
    merge_datasets(args.train_json, args.val_json, args.output_json, args.shuffle, args.seed)


if __name__ == "__main__":
    main()


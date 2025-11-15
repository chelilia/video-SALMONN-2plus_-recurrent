#!/usr/bin/env python3
"""Merge validation dataset into training dataset.

This script merges val.json into train.json, creating a unified training dataset.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from tqdm import tqdm


def merge_datasets(train_path: Path, val_path: Path, output_path: Path, shuffle: bool = True, seed: int = 42):
    """Merge validation dataset into training dataset.
    
    Args:
        train_path: Path to training dataset JSON file
        val_path: Path to validation dataset JSON file
        output_path: Path to save merged dataset
        shuffle: Whether to shuffle the merged dataset
        seed: Random seed for shuffling
    """
    print(f"Loading training dataset: {train_path}")
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    print(f"  Loaded {len(train_data)} training samples")
    
    print(f"Loading validation dataset: {val_path}")
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    print(f"  Loaded {len(val_data)} validation samples")
    
    # Merge datasets
    print("Merging datasets...")
    merged_data = train_data + val_data
    print(f"  Total samples after merging: {len(merged_data)}")
    
    # Shuffle if requested
    if shuffle:
        print(f"Shuffling merged dataset (seed: {seed})...")
        rng = random.Random(seed)
        rng.shuffle(merged_data)
        print("  Dataset shuffled")
    
    # Save merged dataset
    print(f"Saving merged dataset to: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, ensure_ascii=False, indent=2)
    print(f"  Saved {len(merged_data)} samples")
    
    return len(train_data), len(val_data), len(merged_data)


def parse_args():
    parser = argparse.ArgumentParser(description="Merge validation dataset into training dataset")
    parser.add_argument("--train-json", type=Path, required=True,
                        help="Path to training dataset JSON file")
    parser.add_argument("--val-json", type=Path, required=True,
                        help="Path to validation dataset JSON file")
    parser.add_argument("--output-json", type=Path, default=None,
                        help="Path to save merged dataset (default: overwrite train-json)")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="Do not shuffle the merged dataset")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling (default: 42)")
    parser.add_argument("--backup", action="store_true",
                        help="Create backup of original train.json before overwriting")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Check input files
    if not args.train_json.exists():
        print(f"Error: Training dataset not found: {args.train_json}")
        sys.exit(1)
    
    if not args.val_json.exists():
        print(f"Error: Validation dataset not found: {args.val_json}")
        sys.exit(1)
    
    # Determine output path
    if args.output_json is None:
        output_path = args.train_json
        if args.backup:
            backup_path = args.train_json.with_suffix(".json.backup")
            print(f"Creating backup: {backup_path}")
            import shutil
            shutil.copy2(args.train_json, backup_path)
            print(f"  Backup created: {backup_path}")
    else:
        output_path = args.output_json
    
    # Merge datasets
    train_count, val_count, merged_count = merge_datasets(
        args.train_json,
        args.val_json,
        output_path,
        shuffle=not args.no_shuffle,
        seed=args.seed
    )
    
    print("\n" + "=" * 60)
    print("Merge completed!")
    print("=" * 60)
    print(f"Training samples:   {train_count:,}")
    print(f"Validation samples: {val_count:,}")
    print(f"Merged samples:    {merged_count:,}")
    print(f"Output file:        {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()


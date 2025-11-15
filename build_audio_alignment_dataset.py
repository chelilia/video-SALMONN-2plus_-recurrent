#!/usr/bin/env python3
"""Build a unified audio alignment dataset from AudioCaps and LibriSpeech.

This script will:
  1. Load AudioCaps (via ModelScope MsDataset) and persist audio clips to disk.
  2. Traverse LibriSpeech transcripts to pair each utterance with its audio.
  3. Write split JSON files (train / validation) in the llava-style audio conversation format.

Example usage:
    python build_audio_alignment_dataset.py \
        --audiocaps-cache ~/.cache/modelscope/hub/datasets/OpenSound___audio_caps \
        --librispeech-root /data/LibriSpeech \
        --output-json ./data/audio_alignment/librispeech_audiocaps.json \
        --audio-output-dir ./data/audio_alignment/audio

Notes:
  * AudioCaps clips are re-saved as .wav for stable paths.
  * LibriSpeech keeps the original .flac files (no re-encoding required).
  * The script writes JSON in streaming mode to avoid huge memory usage.
"""

import argparse
import json
import random
import sys
import os
import subprocess
from pathlib import Path
from typing import Tuple
from io import BytesIO

import soundfile as sf
import numpy as np
from tqdm import tqdm

try:
    from datasets import load_dataset, Dataset, concatenate_datasets, Audio
    import pyarrow.parquet as pq
    import pyarrow as pa
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("datasets and pyarrow libraries are required. Install them: pip install datasets pyarrow") from exc


def validate_audio_file(audio_path: Path) -> Tuple[bool, str]:
    """验证音频文件是否存在且可读。
    
    Args:
        audio_path: 音频文件路径
        
    Returns:
        (is_valid, reason): 如果文件有效返回 (True, "OK")，否则返回 (False, 错误原因)
    """
    if not audio_path.exists():
        return False, "文件不存在"
    
    if not audio_path.is_file():
        return False, "不是文件"
    
    # 检查文件大小
    try:
        file_size = audio_path.stat().st_size
        if file_size == 0:
            return False, "文件为空"
        if file_size < 1000:  # 小于1KB可能有问题
            return False, f"文件太小 ({file_size} bytes)"
    except Exception as e:
        return False, f"无法获取文件大小: {e}"
    
    # 尝试使用 soundfile 读取文件头（验证格式）
    try:
        with sf.SoundFile(str(audio_path)) as f:
            if f.frames == 0:
                return False, "音频文件帧数为0"
            if f.samplerate == 0:
                return False, "采样率为0"
    except Exception as e:
        return False, f"无法读取音频文件: {str(e)}"
    
    return True, "OK"


def export_audiocaps(cache_dir: Path, audio_dir: Path, base_path: Path = None, server_prefix: str = None, force_regenerate: bool = False, max_samples: int = None):
    """Yield dataset entries for AudioCaps and store audio clips under ``audio_dir``.

    Args:
        cache_dir: ModelScope cache directory containing the downloaded dataset.
        audio_dir: Directory where wav files will be stored (organised by split).
        base_path: Base path for computing relative paths. If None, uses absolute paths.
        server_prefix: Server path prefix for generating server-format paths.
        force_regenerate: Force regenerate audio files even if they exist.
        max_samples: Maximum number of samples to process per split (for testing). If None, process all.

    Yields:
        Dict objects ready to be serialised into JSON.
    """

    dataset_name = "coronary/AudioCaps"
    splits = ["train", "validation", "test"]
    prompt = "<audio>\nPlease describe the audio clip in English."
    stats = {"train": 0, "validation": 0, "test": 0}
    
    # Pre-load train and validation splits to get statistics
    def _load_split_for_stats(split_name):
        """Helper function to load a split and return its size."""
        try:
            if cache_dir.name.startswith("OpenSound"):
                base_cache = cache_dir
            else:
                base_cache = cache_dir / "OpenSound___audio_caps"
            
            arrow_dir = base_cache / "default-836a9e9db4fb19d5" / "0.0.0" / "master"
            if not arrow_dir.exists():
                default_dirs = list(base_cache.glob("default-*"))
                if default_dirs:
                    arrow_dir = default_dirs[0] / "0.0.0" / "master"
            
            if not arrow_dir.exists():
                return 0
            
            split_prefix = f"audio_caps-{split_name}-"
            arrow_files = sorted([f for f in arrow_dir.glob("*.arrow") if f.name.startswith(split_prefix)])
            
            if not arrow_files:
                return 0
            
            datasets_list = []
            for arrow_file in arrow_files:
                try:
                    ds_part = Dataset.from_file(str(arrow_file))
                    datasets_list.append(ds_part)
                except Exception:
                    continue
            
            if not datasets_list:
                return 0
            
            if len(datasets_list) == 1:
                ds = datasets_list[0]
            else:
                ds = concatenate_datasets(datasets_list)
            
            return len(ds)
        except Exception:
            return 0
    
    # Pre-load statistics for train and validation
    stats["train"] = _load_split_for_stats("train")
    stats["validation"] = _load_split_for_stats("validation")
    stats["test"] = _load_split_for_stats("test")
    
    tqdm.write(f"[AudioCaps] Pre-loaded stats: train={stats['train']}, validation={stats['validation']}, test={stats['test']}")

    def generator():
        for split in splits:
            # Load directly from local arrow files to avoid online requests
            try:
                # Find the cache directory structure
                if cache_dir.name.startswith("OpenSound"):
                    base_cache = cache_dir
                else:
                    base_cache = cache_dir / "OpenSound___audio_caps"
                
                # Find arrow files in the cache
                arrow_dir = base_cache / "default-836a9e9db4fb19d5" / "0.0.0" / "master"
                if not arrow_dir.exists():
                    # Try to find any default-* directory
                    default_dirs = list(base_cache.glob("default-*"))
                    if default_dirs:
                        arrow_dir = default_dirs[0] / "0.0.0" / "master"
                
                if not arrow_dir.exists():
                    raise FileNotFoundError(f"Arrow cache directory not found: {arrow_dir}")
                
                # Find arrow files for this specific split (files are named like audio_caps-train-*.arrow)
                split_prefix = f"audio_caps-{split}-"
                arrow_files = sorted([f for f in arrow_dir.glob("*.arrow") if f.name.startswith(split_prefix)])
                
                # Fallback: if no split-specific files found, try all files (for backward compatibility)
                if not arrow_files:
                    tqdm.write(f"[AudioCaps] Warning: No files found with prefix '{split_prefix}', trying all arrow files")
                    arrow_files = sorted(arrow_dir.glob("*.arrow"))
                
                if not arrow_files:
                    raise FileNotFoundError(f"No arrow files found in {arrow_dir} for split {split}")
                
                # Load all arrow files and combine them
                datasets_list = []
                for arrow_file in arrow_files:
                    try:
                        ds_part = Dataset.from_file(str(arrow_file))
                        ds_part = ds_part.cast_column("audio", Audio(decode=False))
                        datasets_list.append(ds_part)
                    except Exception as e:
                        tqdm.write(f"[AudioCaps] Warning: Failed to load {arrow_file}: {e}")
                        continue
                
                if not datasets_list:
                    raise ValueError(f"Failed to load any arrow files from {arrow_dir}")
                
                # Concatenate all parts
                if len(datasets_list) == 1:
                    ds = datasets_list[0]
                else:
                    ds = concatenate_datasets(datasets_list)
                
                # Debug: print dataset info
                if split == "train":  # Only print for first split to avoid spam
                    tqdm.write(f"[AudioCaps] Dataset columns: {ds.column_names}")
                
                # Files are already split by filename, so no need to filter by split column
                # But we can verify if split column exists and matches
                if "split" in ds.column_names:
                    # Verify that all samples match the expected split (for debugging)
                    unique_splits = set(ds["split"])
                    if len(unique_splits) > 1 or (unique_splits and list(unique_splits)[0] not in [split, "val" if split == "validation" else split]):
                        tqdm.write(f"[AudioCaps] Warning: Split column contains unexpected values: {unique_splits}, expected: {split}")
                else:
                    tqdm.write(f"[AudioCaps] No split column found, relying on filename-based split (this is OK)")
                
                tqdm.write(f"[AudioCaps] {split}: Loaded {len(ds)} samples from {len(arrow_files)} files")
                
                # Update stats with actual loaded count (double-check, stats already pre-loaded)
                stats[split] = len(ds)
                
            except Exception as e:
                tqdm.write(f"[AudioCaps] Failed to load {split} split: {e}")
                import traceback
                tqdm.write(traceback.format_exc())
                continue

            split_dir = audio_dir / "audiocaps" / split
            split_dir.mkdir(parents=True, exist_ok=True)

            # Apply max_samples limit if specified
            if max_samples is not None:
                ds = ds.select(range(min(max_samples, len(ds))))
                tqdm.write(f"[AudioCaps] Limiting {split} split to {len(ds)} samples (max_samples={max_samples})")

            for idx, item in enumerate(tqdm(ds, desc=f"AudioCaps-{split}", unit="clip")):
                audio_info = item["audio"]
                audio_array = None
                sampling_rate = None
                audio_source_path = None
                audio_bytes = None
                if isinstance(audio_info, dict):
                    audio_array = audio_info.get("array")
                    sampling_rate = audio_info.get("sampling_rate")
                    audio_source_path = audio_info.get("path")
                    audio_bytes = audio_info.get("bytes")
                    if audio_array is None and audio_bytes is not None:
                        try:
                            with sf.SoundFile(BytesIO(audio_bytes)) as f:
                                audio_array = f.read(dtype='float32')
                                if sampling_rate is None:
                                    sampling_rate = f.samplerate
                        except Exception as e:
                            tqdm.write(f"[AudioCaps] Warning: Failed to decode audio bytes: {e}")
                            audio_array = None
                    if audio_array is None and audio_source_path is not None:
                        candidate_paths = [
                            Path(audio_source_path),
                            (arrow_dir / audio_source_path) if 'arrow_dir' in locals() else None,
                            (base_cache / audio_source_path) if 'base_cache' in locals() else None,
                        ]
                        found_path = None
                        for candidate in candidate_paths:
                            if candidate is None:
                                continue
                            if candidate.exists():
                                found_path = candidate
                                break
                        if found_path is not None:
                            try:
                                audio_array, sampling_rate = sf.read(found_path)
                            except Exception as e:
                                tqdm.write(f"[AudioCaps] Warning: Failed to read audio from {found_path}: {e}")
                                audio_array = None
                        else:
                            if audio_source_path:
                                tqdm.write(f"[AudioCaps] Warning: Audio source path not found: {audio_source_path}")
                if audio_array is None or sampling_rate is None:
                    tqdm.write("[AudioCaps] Warning: Missing audio data, skipping sample")
                    continue
                if not isinstance(audio_array, np.ndarray):
                    audio_array = np.array(audio_array)
                
                # Try multiple possible ID fields
                clip_id = item.get("audiocap_id") or item.get("id") or item.get("youtube_id")
                if clip_id is None:
                    # Fallback to index-based ID if no ID field found
                    clip_id = f"audiocaps_{split}_{idx}"
                    tqdm.write(f"[AudioCaps] Warning: Sample {idx} missing ID field, using fallback ID: {clip_id}")
                    tqdm.write(f"[AudioCaps] Available fields: {list(item.keys())}")

                out_path = split_dir / f"{clip_id}.wav"
                
                # Skip if audio file already exists (for resume capability)
                # Unless force_regenerate is True
                if out_path.exists() and not force_regenerate:
                    tqdm.write(f"[AudioCaps] Skipping existing audio file: {out_path.name}")
                else:
                    if out_path.exists() and force_regenerate:
                        tqdm.write(f"[AudioCaps] Regenerating audio file: {out_path.name}")
                    try:
                        # 确保音频格式正确：单声道、16kHz
                        target_sr = 16000
                        
                        # 转换为 numpy 数组
                        if not isinstance(audio_array, np.ndarray):
                            audio_array = np.array(audio_array)
                        
                        # 确保是单声道（如果是立体声，取平均值）
                        if len(audio_array.shape) > 1 and audio_array.shape[1] > 1:
                            audio_array = np.mean(audio_array, axis=1)
                        
                        # 确保是 1D 数组
                        if len(audio_array.shape) > 1:
                            audio_array = audio_array.squeeze()
                        
                        # 重采样到 16000 Hz（如果需要）
                        if sampling_rate != target_sr:
                            try:
                                # 优先使用 librosa（质量最好）
                                import librosa
                                audio_array = librosa.resample(
                                    audio_array.astype(np.float32),
                                    orig_sr=sampling_rate,
                                    target_sr=target_sr
                                )
                                sampling_rate = target_sr
                            except ImportError:
                                try:
                                    # 备选：使用 scipy.signal.resample
                                    from scipy import signal
                                    num_samples = int(len(audio_array) * target_sr / sampling_rate)
                                    audio_array = signal.resample(audio_array, num_samples)
                                    sampling_rate = target_sr
                                except ImportError:
                                    # 如果没有重采样库，使用简单的线性插值（质量较差，但可用）
                                    ratio = target_sr / sampling_rate
                                    indices = np.arange(0, len(audio_array), 1/ratio)
                                    indices = indices[:int(len(audio_array) * ratio)].astype(int)
                                    audio_array = audio_array[indices]
                                    sampling_rate = target_sr
                                    tqdm.write(f"[AudioCaps] Warning: 使用简单线性插值重采样，质量可能较差")
                        
                        # 确保数据类型和范围正确
                        if audio_array.dtype != np.float32:
                            audio_array = audio_array.astype(np.float32)
                        
                        # 归一化到 [-1, 1]（如果超出范围）
                        max_val = np.max(np.abs(audio_array))
                        if max_val > 1.0:
                            audio_array = audio_array / max_val
                        
                        # 保存为单声道、16kHz、PCM_16 WAV
                        # 确保 audio_array 是 1D 数组（单声道）
                        if len(audio_array.shape) > 1:
                            audio_array = audio_array.squeeze()
                        # 确保是 1D
                        if len(audio_array.shape) == 0:
                            audio_array = audio_array.reshape(1)
                        # 确保是 float32 类型，范围在 [-1, 1]
                        if audio_array.dtype != np.float32:
                            audio_array = audio_array.astype(np.float32)
                        # soundfile 会自动识别 1D 数组为单声道，但为了确保兼容性，我们显式转换为 2D (n_samples, 1)
                        # 这样 soundfile 和 FFmpeg 都能正确识别为单声道
                        audio_2d = audio_array.reshape(-1, 1)
                        
                        # 先保存到临时文件
                        temp_path = out_path.with_suffix('.tmp.wav')
                        sf.write(
                            str(temp_path),
                            audio_2d,
                            target_sr,
                            subtype='PCM_16',  # 16-bit PCM
                            format='WAV'
                        )
                        
                        # 使用 FFmpeg 重新编码以修复 FFmpeg 4 的兼容性问题
                        # 这确保文件能被 torchcodec（通过 FFmpeg）正确解码
                        try:
                            result = subprocess.run(
                                [
                                    'ffmpeg', '-y', '-i', str(temp_path),
                                    '-acodec', 'pcm_s16le',  # 16-bit PCM little-endian
                                    '-ac', '1',  # 单声道
                                    '-ar', '16000',  # 16kHz 采样率
                                    str(out_path)
                                ],
                                capture_output=True,
                                text=True,
                                timeout=30,
                                check=True
                            )
                            # 删除临时文件
                            temp_path.unlink()
                        except subprocess.CalledProcessError as e:
                            # FFmpeg 失败，跳过这个样本（不使用原始文件，因为训练时会失败）
                            tqdm.write(f"[AudioCaps] Error: FFmpeg re-encoding failed for {out_path.name}, skipping sample: {e.stderr}")
                            if temp_path.exists():
                                temp_path.unlink()
                            continue  # Skip this sample
                        except FileNotFoundError:
                            # FFmpeg 不可用，跳过这个样本
                            tqdm.write(f"[AudioCaps] Error: FFmpeg not found, skipping sample {out_path.name}")
                            if temp_path.exists():
                                temp_path.unlink()
                            continue  # Skip this sample
                        except Exception as e:
                            # 其他错误，跳过这个样本
                            tqdm.write(f"[AudioCaps] Error: Error during FFmpeg re-encoding for {out_path.name}, skipping sample: {e}")
                            if temp_path.exists():
                                temp_path.unlink()
                            continue  # Skip this sample
                    except Exception as e:
                        tqdm.write(f"[AudioCaps] Failed to write audio file {out_path.name}: {e}")
                        # 清理临时文件（如果存在）
                        temp_path = out_path.with_suffix('.tmp.wav')
                        if temp_path.exists():
                            try:
                                temp_path.unlink()
                            except:
                                pass
                        continue  # Skip this sample if writing failed

                # 验证音频文件是否存在且可读
                is_valid, reason = validate_audio_file(out_path)
                if not is_valid:
                    tqdm.write(f"[AudioCaps] Invalid audio file {out_path.name}: {reason}")
                    continue  # Skip this sample if validation failed

                # Generate server path if server_prefix is provided, otherwise use relative/absolute path
                if server_prefix:
                    # Convert to server path format: /data/audio_alignment/audio/audiocaps/train/xxx.wav
                    try:
                        relative_path = out_path.relative_to(base_path) if base_path else Path(audio_dir.name) / "audiocaps" / split / out_path.name
                        audio_path_str = f"{server_prefix}/audio_alignment/{relative_path}"
                    except ValueError:
                        # Fallback: construct server path manually
                        audio_path_str = f"{server_prefix}/audio_alignment/audio/audiocaps/{split}/{out_path.name}"
                elif base_path is not None:
                    try:
                        audio_path_str = str(out_path.relative_to(base_path))
                    except ValueError:
                        audio_path_str = str(out_path.resolve())
                else:
                    audio_path_str = str(out_path.resolve())

                caption = item.get("caption", "").strip()
                entry = {
                    "dataset": "AudioCaps",
                    "split": split,
                    "audio": audio_path_str,
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": caption},
                    ],
                }
                # AudioCaps: train -> train, validation -> val, test -> val (test set is used for validation)
                subset = "train" if split == "train" else "val"
                yield entry, subset

    return generator(), stats


def export_librispeech(root: Path, splits: list[str], val_ratio: float, base_path: Path = None, seed: int = 42, server_prefix: str = None, max_samples: int = None):
    """Yield dataset entries for LibriSpeech.

    Args:
        root: Root directory where LibriSpeech splits (e.g., train-clean-100) are extracted.
        splits: List of split folder names to include.
        val_ratio: Ratio of LibriSpeech samples to assign to validation set.
        base_path: Base path for computing relative paths. If None, uses absolute paths.
        seed: Random seed for splitting.
        server_prefix: Server path prefix for generating server-format paths.
        max_samples: Maximum number of samples to process per split (for testing). If None, process all.

    Yields:
        Dict objects ready for JSON serialisation.
    """

    prompt = "<audio>\nPlease transcribe the English speech in this audio clip."
    rng = random.Random(seed)
    
    # Statistics for LibriSpeech splits
    librispeech_stats = {"train": 0, "val": 0}

    def generator():
        for split in splits:
            split_root = root / split
            if not split_root.exists():
                tqdm.write(f"[LibriSpeech] Skip missing split: {split_root}")
                continue

            # 处理嵌套的 LibriSpeech 目录结构
            # 如果存在 split/LibriSpeech/split/ 结构，则使用嵌套路径
            nested_path = split_root / "LibriSpeech" / split
            if nested_path.exists():
                actual_root = nested_path
                tqdm.write(f"[LibriSpeech] Using nested structure: {actual_root}")
            else:
                actual_root = split_root

            # Each chapter directory contains *.trans.txt with utterance transcripts.
            trans_files = list(actual_root.rglob("*.trans.txt"))
            split_train_count = 0
            split_val_count = 0
            processed_count = 0  # Track total processed samples for this split
            
            for trans_path in tqdm(trans_files, desc=f"LibriSpeech-{split}", unit="file"):
                # Check if we've reached max_samples limit
                if max_samples is not None and processed_count >= max_samples:
                    tqdm.write(f"[LibriSpeech] Reached max_samples limit ({max_samples}) for {split} split")
                    break
                
                with trans_path.open("r", encoding="utf-8") as fin:
                    for line in fin:
                        # Check if we've reached max_samples limit
                        if max_samples is not None and processed_count >= max_samples:
                            break
                        
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(" ")
                        utt_id = parts[0]
                        text = " ".join(parts[1:]).strip()
                        audio_path = trans_path.parent / f"{utt_id}.flac"
                        
                        # 验证音频文件是否存在且可读
                        is_valid, reason = validate_audio_file(audio_path)
                        if not is_valid:
                            tqdm.write(f"[LibriSpeech] Invalid audio file {audio_path}: {reason}")
                            continue

                        processed_count += 1

                        # Generate server path if server_prefix is provided, otherwise use relative/absolute path
                        if server_prefix:
                            # Convert to server path format: /data/audio/LibriSpeech/train-clean-100/.../xxx.flac
                            path_str = str(audio_path)
                            if "LibriSpeech" in path_str:
                                # Handle nested structure: data/audio/LibriSpeech/train-clean-100/LibriSpeech/train-clean-100/...
                                # We want: /data/audio/LibriSpeech/train-clean-100/...
                                # Find the last occurrence of LibriSpeech/ followed by split name
                                # Example: data/audio/LibriSpeech/train-clean-100/LibriSpeech/train-clean-100/...
                                # We want: /data/audio/LibriSpeech/train-clean-100/...
                                parts = path_str.split("/")
                                librispeech_idx = -1
                                split_idx = -1
                                # Search from end to find the last matching LibriSpeech/split pattern
                                for i in range(len(parts) - 1, -1, -1):
                                    if parts[i] == "LibriSpeech" and i + 1 < len(parts) and parts[i+1] == split:
                                        librispeech_idx = i
                                        split_idx = i + 1
                                        break  # Found the last matching occurrence
                                
                                if librispeech_idx >= 0 and split_idx >= 0:
                                    # Extract from LibriSpeech/split_name onwards
                                    librispeech_part = "/".join(parts[librispeech_idx:])
                                    audio_path_str = f"{server_prefix}/audio/{librispeech_part}"
                                else:
                                    # Fallback: extract from first LibriSpeech occurrence
                                    librispeech_idx = path_str.find("LibriSpeech")
                                    if librispeech_idx >= 0:
                                        librispeech_part = path_str[librispeech_idx:]
                                        audio_path_str = f"{server_prefix}/audio/{librispeech_part}"
                                    else:
                                        audio_path_str = f"{server_prefix}/audio/{split}/{audio_path.name}"
                            else:
                                # Fallback: construct path manually
                                audio_path_str = f"{server_prefix}/audio/LibriSpeech/{split}/{audio_path.name}"
                        elif base_path is not None:
                            try:
                                audio_path_str = str(audio_path.relative_to(base_path))
                            except ValueError:
                                audio_path_str = str(audio_path.resolve())
                        else:
                            audio_path_str = str(audio_path.resolve())

                        entry = {
                            "dataset": "LibriSpeech",
                            "split": split,
                            "audio": audio_path_str,
                            "conversations": [
                                {"from": "human", "value": prompt},
                                {"from": "gpt", "value": text},
                            ],
                        }
                        subset = "val" if rng.random() < val_ratio else "train"
                        librispeech_stats[subset] += 1
                        if subset == "val":
                            split_val_count += 1
                        else:
                            split_train_count += 1
                        yield entry, subset
            
            # Print statistics for this split
            total_split = split_train_count + split_val_count
            if total_split > 0:
                actual_ratio = split_val_count / total_split
                tqdm.write(f"[LibriSpeech] {split}: {split_train_count} train, {split_val_count} val (ratio: {actual_ratio:.4f}, target: {val_ratio:.4f})")

    return generator()


def write_split_datasets(entries, train_path: Path, val_path: Path):
    """Streaming write for train / validation datasets."""

    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)

    train_count = 0
    val_count = 0
    
    # 使用临时文件，确保原子性写入
    train_tmp = train_path.with_suffix('.tmp.json')
    val_tmp = val_path.with_suffix('.tmp.json')

    try:
        with train_tmp.open("w", encoding="utf-8") as f_train, val_tmp.open("w", encoding="utf-8") as f_val:
            f_train.write("[\n")
            f_val.write("[\n")
            first_train = True
            first_val = True

            for entry, subset in entries:
                try:
                    if subset == "train":
                        if not first_train:
                            f_train.write(",\n")
                        json.dump(entry, f_train, ensure_ascii=False)
                        first_train = False
                        train_count += 1
                    else:
                        if not first_val:
                            f_val.write(",\n")
                        json.dump(entry, f_val, ensure_ascii=False)
                        first_val = False
                        val_count += 1
                except Exception as e:
                    tqdm.write(f"Warning: Failed to write entry: {e}")
                    import traceback
                    tqdm.write(traceback.format_exc())
                    continue  # Skip this entry and continue

            f_train.write("\n]\n")
            f_val.write("\n]\n")
        
        # 原子性移动文件
        train_tmp.replace(train_path)
        val_tmp.replace(val_path)
        
    except Exception as e:
        # 如果出错，清理临时文件
        if train_tmp.exists():
            train_tmp.unlink()
        if val_tmp.exists():
            val_tmp.unlink()
        raise

    return train_count, val_count


def parse_args():
    parser = argparse.ArgumentParser(description="Build unified audio alignment dataset")
    parser.add_argument("--audiocaps-cache", type=Path, required=True,
                        help="Cache directory of the downloaded AudioCaps dataset (ModelScope cache root).")
    parser.add_argument("--audio-output-dir", type=Path, required=True,
                        help="Directory to store extracted AudioCaps audio clips.")
    parser.add_argument("--librispeech-root", type=Path, required=True,
                        help="Root directory of extracted LibriSpeech splits (train-clean-100, etc.).")
    parser.add_argument("--librispeech-splits", nargs="*",
                        default=["train-clean-100", "train-clean-360", "train-other-500",
                                 "dev-clean", "dev-other", "test-clean", "test-other"],
                        help="LibriSpeech split folder names to include.")
    parser.add_argument("--output-json", type=Path, required=True,
                        help="Path to save the training split JSON.")
    parser.add_argument("--val-output-json", type=Path, required=True,
                        help="Path to save the validation split JSON.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing output files. By default, script will exit if output files exist.")
    parser.add_argument("--librispeech-val-ratio", type=float, default=None,
                        help="Validation ratio for LibriSpeech samples. If not specified, uses AudioCaps train/val ratio.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for LibriSpeech train/val splitting. Default: 42")
    parser.add_argument("--server-prefix", type=str, default=None,
                        help="Server path prefix (e.g., /data). If provided, paths will be generated in server format directly.")
    parser.add_argument("--force-regenerate-audio", action="store_true",
                        help="Force regenerate AudioCaps WAV files even if they already exist. Useful for fixing format issues.")
    parser.add_argument("--max-audiocaps-samples", type=int, default=None,
                        help="Maximum number of AudioCaps samples to process per split (for testing). If not specified, process all.")
    parser.add_argument("--max-librispeech-samples", type=int, default=None,
                        help="Maximum number of LibriSpeech samples to process per split (for testing). If not specified, process all.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Check if output files exist
    if not args.overwrite:
        if args.output_json.exists() or args.val_output_json.exists():
            print(f"Error: Output files already exist:")
            if args.output_json.exists():
                print(f"  - {args.output_json}")
            if args.val_output_json.exists():
                print(f"  - {args.val_output_json}")
            print("Use --overwrite to overwrite existing files.")
            sys.exit(1)

    # Use output_json's parent directory as base path for relative paths
    base_path = args.output_json.parent.resolve()
    
    # If server_prefix is provided, use it; otherwise use base_path for relative paths
    server_prefix = args.server_prefix
    
    audiocaps_iter, audiocaps_stats = export_audiocaps(args.audiocaps_cache, args.audio_output_dir, base_path=base_path, server_prefix=server_prefix, force_regenerate=args.force_regenerate_audio, max_samples=args.max_audiocaps_samples)

    train_count = audiocaps_stats["train"]
    val_count = audiocaps_stats["validation"]
    if train_count == 0:
        tqdm.write("[AudioCaps] Warning: train split size is 0, default val ratio 0.1 will be used.")
        audiocaps_val_ratio = 0.1
    else:
        audiocaps_val_ratio = val_count / train_count

    # Use user-specified val_ratio if provided, otherwise use AudioCaps ratio
    librispeech_val_ratio = args.librispeech_val_ratio if args.librispeech_val_ratio is not None else audiocaps_val_ratio
    tqdm.write(f"[LibriSpeech] Using validation ratio: {librispeech_val_ratio:.4f} (seed: {args.seed})")
    
    librispeech_iter = export_librispeech(args.librispeech_root, args.librispeech_splits, librispeech_val_ratio, base_path=base_path, seed=args.seed, server_prefix=server_prefix, max_samples=args.max_librispeech_samples)

    def iterator():
        yield from audiocaps_iter
        yield from librispeech_iter

    train_written, val_written = write_split_datasets(iterator(), args.output_json, args.val_output_json)
    print(f"Train dataset saved to: {args.output_json} ({train_written} samples)")
    print(f"Validation dataset saved to: {args.val_output_json} ({val_written} samples)")


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()

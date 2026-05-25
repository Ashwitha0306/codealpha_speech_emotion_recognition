"""
setup_dataset.py
-----------------
Helper utility: automatically organises a downloaded RAVDESS dataset
into the folder structure expected by train_model.py.

Usage:
  python setup_dataset.py --src path/to/ravdess_raw --dst dataset

What it does:
  - Reads every .wav file in --src (recursively)
  - Parses the RAVDESS filename to extract the emotion code
  - Copies the file into  --dst/<emotion>/filename.wav
"""

import os
import sys
import shutil
import glob
import argparse

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "neutral",   # calm → merge into neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprise",
}

KEEP_EMOTIONS = {"neutral", "happy", "sad", "angry", "fearful", "surprise"}


def parse_emotion(filename: str):
    """Extract emotion string from a RAVDESS filename."""
    parts = os.path.splitext(os.path.basename(filename))[0].split("-")
    if len(parts) < 3:
        return None
    code = parts[2]
    return RAVDESS_EMOTIONS.get(code)


def organise(src_dir: str, dst_dir: str, dry_run: bool = False):
    wav_files = glob.glob(os.path.join(src_dir, "**", "*.wav"), recursive=True)

    if not wav_files:
        print(f"[ERROR] No .wav files found in '{src_dir}'")
        sys.exit(1)

    print(f"Found {len(wav_files)} .wav files in '{src_dir}'")
    copied = skipped = 0

    for src_path in wav_files:
        emotion = parse_emotion(src_path)
        if emotion not in KEEP_EMOTIONS:
            skipped += 1
            continue

        dest_folder = os.path.join(dst_dir, emotion)
        dest_path   = os.path.join(dest_folder, os.path.basename(src_path))

        if not dry_run:
            os.makedirs(dest_folder, exist_ok=True)
            shutil.copy2(src_path, dest_path)

        copied += 1

    print(f"\n{'[DRY RUN] Would copy' if dry_run else 'Copied'} {copied} files → '{dst_dir}/'")
    print(f"Skipped {skipped} files (emotion not in keep-list)")

    if not dry_run:
        print("\nDataset folder structure:")
        for emo in sorted(KEEP_EMOTIONS):
            folder = os.path.join(dst_dir, emo)
            if os.path.exists(folder):
                n = len(glob.glob(os.path.join(folder, "*.wav")))
                print(f"  {emo:<12} → {n} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Organise RAVDESS into labelled folders")
    parser.add_argument("--src", default="ravdess_raw",
                        help="Source directory containing raw RAVDESS .wav files")
    parser.add_argument("--dst", default="dataset",
                        help="Destination directory for organised dataset")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview actions without copying files")
    args = parser.parse_args()

    organise(args.src, args.dst, dry_run=args.dry_run)

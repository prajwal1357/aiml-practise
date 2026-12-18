"""Download and sample a balanced Rock-Paper-Scissors dataset."""

from __future__ import annotations

import argparse
import random
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.config import (
    CLASSES,
    DATASET_ARCHIVE_NAME,
    DATASET_DIR,
    DATASET_URL,
    RANDOM_SEED,
    RAW_ARCHIVE_DIR,
    SAMPLES_PER_CLASS,
    TEST_SIZE,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _find_class_dirs(root: Path) -> dict[str, Path]:
    """Locate class subdirectories inside an extracted dataset archive."""
    found: dict[str, Path] = {}
    for cls in CLASSES:
        candidates = [p for p in root.rglob(cls) if p.is_dir()]
        for candidate in candidates:
            has_images = any(
                f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                for f in candidate.iterdir()
            )
            if has_images:
                found[cls] = candidate
                break
    missing = [cls for cls in CLASSES if cls not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not find image directories for classes {missing} under {root}"
        )
    return found


def download_and_prepare(
    samples_per_class: int = SAMPLES_PER_CLASS,
    force: bool = False,
) -> Path:
    """Download the public RPS archive and sample a balanced local dataset."""
    if DATASET_DIR.exists() and not force:
        counts = {
            cls: len(list((DATASET_DIR / cls).glob("*")))
            if (DATASET_DIR / cls).exists()
            else 0
            for cls in CLASSES
        }
        if all(counts[cls] >= samples_per_class for cls in CLASSES):
            print(f"Dataset already prepared at {DATASET_DIR}: {counts}")
            return DATASET_DIR

    RAW_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_ARCHIVE_DIR / DATASET_ARCHIVE_NAME

    if not archive_path.exists() or force:
        print(f"Downloading dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, archive_path)
        print(f"Saved archive to {archive_path}")
    else:
        print(f"Using cached archive at {archive_path}")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(tmp_path)

        class_dirs = _find_class_dirs(tmp_path)
        for cls in CLASSES:
            files = sorted(
                f
                for f in class_dirs[cls].iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            chosen = rng.sample(files, min(samples_per_class, len(files)))
            target_dir = DATASET_DIR / cls
            target_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_file in enumerate(chosen):
                dst_file = target_dir / f"{cls}_{idx:03d}{src_file.suffix.lower()}"
                shutil.copy2(src_file, dst_file)
            print(f"Prepared {len(chosen)} images for '{cls}' -> {target_dir}")

    return DATASET_DIR


def load_dataset_splits(
    dataset_dir: Path = DATASET_DIR,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[list[Path], list[Path], list[int], list[int]]:
    """Load image paths and return a deterministic stratified train/test split."""
    paths: list[Path] = []
    labels: list[int] = []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"Missing class folder {cls_dir}. Run `python -m src.download_data` first."
            )
        cls_files = sorted(
            f
            for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        paths.extend(cls_files)
        labels.extend([label_idx] * len(cls_files))

    x_train, x_test, y_train, y_test = train_test_split(
        paths,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    return x_train, x_test, y_train, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the RPS dataset.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help="Number of images to sample per class.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite the prepared dataset directory.",
    )
    args = parser.parse_args()
    download_and_prepare(samples_per_class=args.samples_per_class, force=args.force)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split two-line mixed labels into segmentation and OBB label files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("training/dataset"),
        help="Dataset root containing seg/ and obb/ directories.",
    )
    parser.add_argument(
        "--source-task",
        choices=("seg", "obb"),
        default="seg",
        help="Task directory to use as the mixed-label source.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Dataset splits to process.",
    )
    return parser.parse_args()


def choose_lines(lines: list[str]) -> tuple[str, str | None]:
    if len(lines) == 1:
        seg_line = lines[0]
        seg_tokens = len(seg_line.split())
        if seg_tokens <= 5:
            raise ValueError(f"Expected segmentation source line to have more than 5 tokens, found {seg_tokens}")
        return seg_line, None
    if len(lines) != 2:
        raise ValueError(f"Expected 1 or 2 non-empty lines, found {len(lines)}")

    parsed = [(line, len(line.split())) for line in lines]
    parsed.sort(key=lambda item: item[1])

    obb_line, obb_tokens = parsed[0]
    seg_line, seg_tokens = parsed[1]

    if obb_tokens != 5:
        raise ValueError(f"Expected OBB line to have 5 tokens, found {obb_tokens}")
    if seg_tokens <= obb_tokens:
        raise ValueError(f"Expected segmentation line to be longer than OBB line, found {seg_tokens}")

    return seg_line, obb_line


def polygon_to_obb_line(seg_line: str) -> str:
    parts = seg_line.split()
    class_id = parts[0]
    coords = np.array([float(value) for value in parts[1:]], dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(coords)
    box = cv2.boxPoints(rect)
    box = np.clip(box, 0.0, 1.0).reshape(-1)
    return " ".join([class_id, *[f"{value:.6f}" for value in box]])


def split_labels(dataset_root: Path, source_task: str, splits: list[str]) -> dict[str, int]:
    stats = {"files": 0}

    for split in splits:
        source_dir = dataset_root / source_task / split / "labels"
        seg_dir = dataset_root / "seg" / split / "labels"
        obb_dir = dataset_root / "obb" / split / "labels"

        if not source_dir.exists():
            raise FileNotFoundError(f"Missing source labels directory: {source_dir}")

        for label_path in sorted(source_dir.glob("*.txt")):
            lines = [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
            seg_line, _obb_line = choose_lines(lines)
            (seg_dir / label_path.name).write_text(seg_line + "\n")
            (obb_dir / label_path.name).write_text(polygon_to_obb_line(seg_line) + "\n")
            stats["files"] += 1

    return stats


def main() -> None:
    args = parse_args()
    stats = split_labels(args.dataset_root, args.source_task, args.splits)
    print(f"Processed {stats['files']} files.")


if __name__ == "__main__":
    main()

"""Extract and cache frozen backbone embeddings on GPU for train/val (or test on --include-test)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.features import get_or_extract_split_embeddings  # noqa: E402

JOBS = [
    ("rad_dino", "raw"),
    ("rad_dino", "letterbox_trim"),
    ("rad_dino", "intensity_norm"),
    ("dinov2_base", "raw"),
    ("biomedclip", "raw"),
    ("densenet121_in", "raw"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data_medimeta")
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()

    data_path = REPO_ROOT / args.data_path
    cache_dir = REPO_ROOT / "cache" / "embeddings"
    splits = ["train", "val", "test"] if args.include_test else ["train", "val"]

    for backbone, pre in JOBS:
        for sp in splits:
            try:
                emb, lbls, _ = get_or_extract_split_embeddings(
                    backbone_name=backbone,
                    split=sp,
                    preprocess_mode=pre,
                    data_path=data_path,
                    cache_dir=cache_dir,
                    batch_size=64,
                )
                print(f"[OK] {backbone} | {pre} | {sp}: {emb.shape}")
            except Exception as exc:
                print(f"[ERR] {backbone} | {pre} | {sp}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

CLASS_MAP = {
    "Back": "face_up",
    "Side": "side",
    "Fetal": "fetal",
    "Stomach": "prone",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def prepare(raw_dir: str, out_dir: str, val_ratio: float = 0.2, seed: int = 42) -> None:
    raw_train = Path(raw_dir) / "train"
    out_train = Path(out_dir) / "train"
    out_val = Path(out_dir) / "val"

    rng = random.Random(seed)

    for src_name, dst_name in CLASS_MAP.items():
        src_dir = raw_train / src_name
        if not src_dir.exists():
            print(f"건너뜀 (폴더 없음): {src_dir}")
            continue

        images = [p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        rng.shuffle(images)

        val_count = max(1, int(len(images) * val_ratio))
        val_images = images[:val_count]
        train_images = images[val_count:]

        train_dst = out_train / dst_name
        val_dst = out_val / dst_name
        train_dst.mkdir(parents=True, exist_ok=True)
        val_dst.mkdir(parents=True, exist_ok=True)

        for img in train_images:
            shutil.copy2(img, train_dst / img.name)
        for img in val_images:
            shutil.copy2(img, val_dst / img.name)

        print(f"{src_name} -> {dst_name}: train {len(train_images)}장, val {len(val_images)}장")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roboflow에서 받은 Folder Structure 데이터셋을 dataset/train,val/<class> 형태로 재정리"
    )
    parser.add_argument("raw_dir", help="압축 푼 roboflow 데이터 폴더 (train 폴더를 포함하는 경로)")
    parser.add_argument("out_dir", help="정리된 결과를 저장할 폴더 (예: dataset)")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    prepare(args.raw_dir, args.out_dir, args.val_ratio)


if __name__ == "__main__":
    main()

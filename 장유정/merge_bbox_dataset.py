from __future__ import annotations

import argparse
from pathlib import Path

import cv2

CLASS_NAMES = ["lateral", "objects", "prone", "supine"]

CLASS_MAP = {
    "lateral": "side",
    "prone": "prone",
    "supine": "face_up",
}

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
}


def crop_boxes(raw_dir: str, out_dir: str) -> None:
    raw_root = Path(raw_dir)
    out_root = Path(out_dir)

    total_counts: dict[str, int] = {}

    for src_split, dst_split in SPLIT_MAP.items():
        images_dir = raw_root / src_split / "images"
        labels_dir = raw_root / src_split / "labels"
        if not images_dir.exists():
            print(f"건너뜀 (폴더 없음): {images_dir}")
            continue

        for label_path in labels_dir.glob("*.txt"):
            image_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = images_dir / (label_path.stem + ext)
                if candidate.exists():
                    image_path = candidate
                    break
            if image_path is None:
                continue

            img = cv2.imread(str(image_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            lines = label_path.read_text().strip().splitlines()
            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                if class_id >= len(CLASS_NAMES):
                    continue
                class_name = CLASS_NAMES[class_id]
                dst_class = CLASS_MAP.get(class_name)
                if dst_class is None:
                    continue

                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = max(int((xc - bw / 2) * w), 0)
                y1 = max(int((yc - bh / 2) * h), 0)
                x2 = min(int((xc + bw / 2) * w), w)
                y2 = min(int((yc + bh / 2) * h), h)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img[y1:y2, x1:x2]
                dst_dir = out_root / dst_split / dst_class
                dst_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"bbox_{label_path.stem}_{i}.jpg"
                cv2.imwrite(str(dst_dir / out_name), crop)

                key = f"{dst_split}/{dst_class}"
                total_counts[key] = total_counts.get(key, 0) + 1

    for key, count in sorted(total_counts.items()):
        print(f"{key}: {count}장 추가됨")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO Object Detection 포맷 데이터셋의 바운딩박스를 잘라내 분류용 dataset/train,val/<class>에 합침"
    )
    parser.add_argument("raw_dir", help="압축 푼 원본 폴더 (train/valid 하위폴더 포함)")
    parser.add_argument("out_dir", help="합쳐질 대상 dataset 폴더")
    args = parser.parse_args()

    crop_boxes(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse

from ultralytics import YOLO

CLASS_NAMES_EN = ["face_up", "side", "fetal", "prone"]


def train(data_dir: str, epochs: int, imgsz: int, model_size: str) -> str:
    model = YOLO(f"yolov8{model_size}-cls.pt")
    results = model.train(data=data_dir, epochs=epochs, imgsz=imgsz)
    return str(results.save_dir / "weights" / "best.pt")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="수면 자세 4종(face_up/side/fetal/prone)을 YOLOv8 분류 모델로 파인튜닝"
    )
    parser.add_argument(
        "data_dir",
        help="dataset 폴더 경로. 구조: data_dir/train/<class>/*.jpg, data_dir/val/<class>/*.jpg "
        "(<class>는 face_up/side/fetal/prone)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--model-size", choices=["n", "s", "m", "l", "x"], default="n")
    args = parser.parse_args()

    weights_path = train(args.data_dir, args.epochs, args.imgsz, args.model_size)
    print(f"학습 완료. 가중치 저장 위치: {weights_path}")
    print("posture_analyzer.analyze_video(..., classifier_weights=weights_path) 로 바로 사용 가능")


if __name__ == "__main__":
    main()

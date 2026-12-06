from __future__ import annotations

import argparse
import os

import cv2


def extract_frames(video_path: str, out_dir: str, interval_seconds: float = 2.0) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(int(round(fps * interval_seconds)), 1)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            out_path = os.path.join(out_dir, f"{base_name}_{frame_idx:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="녹화 영상에서 일정 간격으로 프레임을 뽑아 라벨링용 이미지 풀을 만든다"
    )
    parser.add_argument("video", help="녹화 영상 경로")
    parser.add_argument("out_dir", help="추출한 이미지를 저장할 폴더")
    parser.add_argument("--interval", type=float, default=2.0, help="추출 간격(초)")
    args = parser.parse_args()

    saved = extract_frames(args.video, args.out_dir, args.interval)
    print(f"{saved}장 저장됨 -> {args.out_dir}")
    print("이 폴더의 이미지를 face_up / side / fetal / prone 4개 폴더로 직접 분류해서")
    print("dataset/train/<class>, dataset/val/<class> 구조로 옮기면 학습 준비 끝")


if __name__ == "__main__":
    main()

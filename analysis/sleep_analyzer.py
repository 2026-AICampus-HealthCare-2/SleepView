from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from typing import Optional

import cv2

from posture_analyzer import PostureResult, analyze_video
from sound_analyzer import SoundResult, analyze_audio


def extract_audio(video_path: str) -> str:
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_path]
    subprocess.run(cmd, check=True, capture_output=True)
    return wav_path


def get_video_duration_seconds(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frame_count / fps if fps else 0.0


def analyze_sleep_video(
    video_path: str,
    yolo_model: str = "yolov8n-pose.pt",
    audio_model: Optional[str] = None,
) -> dict:
    posture: PostureResult = analyze_video(video_path, model_path=yolo_model)

    wav_path = extract_audio(video_path)
    try:
        sound_kwargs = {"model_name": audio_model} if audio_model else {}
        sound: SoundResult = analyze_audio(wav_path, **sound_kwargs)
    finally:
        os.remove(wav_path)

    duration_seconds = get_video_duration_seconds(video_path)

    return {
        "tossCount": posture.toss_count,
        "dominantPosture": posture.dominant_posture,
        "postureRatio": posture.posture_ratio,
        "soundType": sound.dominant_sound,
        "soundSeconds": sound.sound_seconds,
        "totalSleepMinutes": round(duration_seconds / 60),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="녹화된 수면 영상에서 자세/뒤척임(YOLO)과 소리 이벤트(HuggingFace)를 분석"
    )
    parser.add_argument("video", help="오디오 트랙이 포함된 녹화 영상 경로")
    parser.add_argument("--yolo-model", default="yolov8n-pose.pt")
    parser.add_argument("--audio-model", default=None)
    parser.add_argument("--out", default=None, help="결과 JSON을 저장할 경로")
    args = parser.parse_args()

    result = analyze_sleep_video(args.video, yolo_model=args.yolo_model, audio_model=args.audio_model)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)


if __name__ == "__main__":
    main()

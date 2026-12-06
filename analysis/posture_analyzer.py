from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

POSTURE_FACE_UP = "천장 보기"
POSTURE_SIDE = "옆으로 눕기"
POSTURE_FETAL = "새우잠"
POSTURE_PRONE = "엎드리기"

KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR = 0, 1, 2, 3, 4
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_KNEE, KP_R_KNEE = 13, 14

CONF_THRESHOLD = 0.4

# train_posture_classifier.py로 학습한 분류기가 쓰는 영문 클래스명 <-> 한글 라벨 매핑
CLASS_EN_TO_KO = {
    "face_up": POSTURE_FACE_UP,
    "side": POSTURE_SIDE,
    "fetal": POSTURE_FETAL,
    "prone": POSTURE_PRONE,
}


def load_posture_classifier(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def classify_posture_with_model(frame_crop, classifier: YOLO) -> Optional[str]:
    if frame_crop is None or frame_crop.size == 0:
        return None
    result = classifier.predict(frame_crop, verbose=False)[0]
    if result.probs is None:
        return None
    class_name = classifier.names[int(result.probs.top1)]
    return CLASS_EN_TO_KO.get(class_name)


@dataclass
class FrameSample:
    timestamp: float
    posture: Optional[str]
    centroid: Optional[np.ndarray]


@dataclass
class PostureResult:
    dominant_posture: str
    posture_ratio: Dict[str, float]
    toss_count: int
    frames_analyzed: int
    frames_with_person: int
    timeline: List[FrameSample] = field(default_factory=list)


def _visible(keypoints: np.ndarray, idx: int):
    x, y, conf = keypoints[idx]
    return conf >= CONF_THRESHOLD, np.array([x, y])


def classify_posture(keypoints: np.ndarray) -> Optional[str]:
    nose_v, _ = _visible(keypoints, KP_NOSE)
    l_eye_v, _ = _visible(keypoints, KP_L_EYE)
    r_eye_v, _ = _visible(keypoints, KP_R_EYE)
    l_shoulder_v, l_shoulder = _visible(keypoints, KP_L_SHOULDER)
    r_shoulder_v, r_shoulder = _visible(keypoints, KP_R_SHOULDER)
    l_hip_v, l_hip = _visible(keypoints, KP_L_HIP)
    r_hip_v, r_hip = _visible(keypoints, KP_R_HIP)
    l_knee_v, l_knee = _visible(keypoints, KP_L_KNEE)
    r_knee_v, r_knee = _visible(keypoints, KP_R_KNEE)

    if not (l_shoulder_v or r_shoulder_v):
        return None

    face_visible = nose_v or l_eye_v or r_eye_v

    # 양쪽 어깨가 모두 보이면 카메라를 정면(등/얼굴)으로 향하고 있는 상태
    if l_shoulder_v and r_shoulder_v:
        return POSTURE_FACE_UP if face_visible else POSTURE_PRONE

    # 한쪽 어깨만 보이면 몸이 옆으로 돌아간 상태 -> 무릎이 얼마나 접혔는지로 새우잠 여부 판단
    if l_hip_v and l_knee_v:
        shoulder, hip, knee = l_shoulder, l_hip, l_knee
    elif r_hip_v and r_knee_v:
        shoulder, hip, knee = r_shoulder, r_hip, r_knee
    else:
        return POSTURE_SIDE

    torso_len = np.linalg.norm(shoulder - hip)
    hip_knee_dist = np.linalg.norm(hip - knee)
    if torso_len > 0 and hip_knee_dist / torso_len < 0.6:
        return POSTURE_FETAL
    return POSTURE_SIDE


def _count_tosses(
    timeline: List[FrameSample],
    diag: float,
    min_stable_seconds: float,
    movement_threshold: float,
) -> int:
    stable_posture: Optional[str] = None
    stable_since: Optional[float] = None
    last_confirmed_posture: Optional[str] = None
    last_event_time = float("-inf")
    toss_count = 0
    prev_centroid: Optional[np.ndarray] = None
    prev_time: Optional[float] = None

    for sample in timeline:
        if sample.posture:
            if sample.posture != stable_posture:
                stable_posture = sample.posture
                stable_since = sample.timestamp
            elif (
                stable_since is not None
                and sample.timestamp - stable_since >= min_stable_seconds
                and stable_posture != last_confirmed_posture
                and sample.timestamp - last_event_time >= min_stable_seconds
            ):
                toss_count += 1
                last_confirmed_posture = stable_posture
                last_event_time = sample.timestamp

        if (
            sample.centroid is not None
            and prev_centroid is not None
            and prev_time is not None
            and sample.timestamp - prev_time > 0
        ):
            displacement = np.linalg.norm(sample.centroid - prev_centroid) / diag
            if displacement >= movement_threshold and sample.timestamp - last_event_time >= min_stable_seconds:
                toss_count += 1
                last_event_time = sample.timestamp

        if sample.centroid is not None:
            prev_centroid = sample.centroid
            prev_time = sample.timestamp

    return toss_count


def analyze_video(
    video_path: str,
    model_path: str = "yolov8n-pose.pt",
    sample_fps: float = 1.0,
    min_stable_seconds: float = 8.0,
    movement_threshold: float = 0.15,
    classifier_weights: Optional[str] = None,
) -> PostureResult:
    model = YOLO(model_path)
    classifier = load_posture_classifier(classifier_weights) if classifier_weights else None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(int(round(video_fps / sample_fps)), 1)
    diag = np.linalg.norm(
        [cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1, cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1]
    )

    timeline: List[FrameSample] = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / video_fps
        result = model.predict(frame, verbose=False)[0]

        posture = None
        centroid = None
        if result.keypoints is not None and len(result.keypoints.data) > 0:
            if result.boxes is not None and len(result.boxes) > 0:
                areas = (result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]).cpu().numpy()
                person_idx = int(np.argmax(areas))
            else:
                person_idx = 0
            kp = result.keypoints.data[person_idx].cpu().numpy()

            if classifier is not None and result.boxes is not None and len(result.boxes) > 0:
                x1, y1, x2, y2 = result.boxes.xyxy[person_idx].cpu().numpy().astype(int)
                crop = frame[max(y1, 0) : y2, max(x1, 0) : x2]
                posture = classify_posture_with_model(crop, classifier)
            else:
                posture = classify_posture(kp)

            visible_pts = kp[kp[:, 2] >= CONF_THRESHOLD][:, :2]
            if len(visible_pts):
                centroid = visible_pts.mean(axis=0)

        timeline.append(FrameSample(timestamp=timestamp, posture=posture, centroid=centroid))
        frame_idx += 1

    cap.release()

    frames_with_person = sum(1 for s in timeline if s.posture is not None)
    toss_count = _count_tosses(timeline, float(diag) or 1.0, min_stable_seconds, movement_threshold)

    posture_counts: Dict[str, int] = {}
    for s in timeline:
        if s.posture:
            posture_counts[s.posture] = posture_counts.get(s.posture, 0) + 1
    total = sum(posture_counts.values()) or 1
    posture_ratio = {k: round(v / total, 3) for k, v in posture_counts.items()}
    dominant_posture = max(posture_counts, key=posture_counts.get) if posture_counts else POSTURE_FACE_UP

    return PostureResult(
        dominant_posture=dominant_posture,
        posture_ratio=posture_ratio,
        toss_count=toss_count,
        frames_analyzed=len(timeline),
        frames_with_person=frames_with_person,
        timeline=timeline,
    )

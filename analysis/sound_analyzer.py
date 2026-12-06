from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import librosa
from transformers import pipeline

SOUND_SNORING = "snoring"
SOUND_GRINDING = "grinding"
SOUND_TALKING = "talking"

# AudioSet 라벨(영문)을 세 가지 수면음 범주로 매핑하는 키워드 규칙.
# 범용 사운드 이벤트 모델이라 정확도가 떨어질 수 있으니, 실사용 전에는
# 코골이/이갈이/잠꼬대로 라벨링된 데이터로 파인튜닝한 분류기 교체를 권장.
_LABEL_KEYWORDS = {
    SOUND_SNORING: ("snor",),
    SOUND_GRINDING: ("grind", "gnash", "creak", "squeak"),
    SOUND_TALKING: ("speech", "talk", "mumbl", "whisper", "mutter", "conversation"),
}

DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16000


@dataclass
class SoundSegment:
    start: float
    end: float
    label: Optional[str]
    score: float


@dataclass
class SoundResult:
    dominant_sound: Optional[str]
    sound_seconds: Dict[str, float]
    segments: List[SoundSegment] = field(default_factory=list)


def _map_label(raw_label: str) -> Optional[str]:
    lowered = raw_label.lower()
    for sound_type, keywords in _LABEL_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return sound_type
    return None


def analyze_audio(
    audio_path: str,
    window_seconds: float = 5.0,
    confidence_threshold: float = 0.15,
    model_name: str = DEFAULT_MODEL,
) -> SoundResult:
    classifier = pipeline("audio-classification", model=model_name)
    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

    window_size = int(window_seconds * SAMPLE_RATE)
    segments: List[SoundSegment] = []
    sound_seconds: Dict[str, float] = {SOUND_SNORING: 0.0, SOUND_GRINDING: 0.0, SOUND_TALKING: 0.0}

    for start_sample in range(0, len(waveform), window_size):
        chunk = waveform[start_sample : start_sample + window_size]
        if len(chunk) < SAMPLE_RATE * 0.5:
            continue

        start_time = start_sample / SAMPLE_RATE
        end_time = start_time + len(chunk) / SAMPLE_RATE

        predictions = classifier(chunk, sampling_rate=SAMPLE_RATE, top_k=5)
        matched_label = None
        matched_score = 0.0
        for pred in predictions:
            if pred["score"] < confidence_threshold:
                continue
            mapped = _map_label(pred["label"])
            if mapped:
                matched_label = mapped
                matched_score = pred["score"]
                break

        segments.append(SoundSegment(start=start_time, end=end_time, label=matched_label, score=matched_score))
        if matched_label:
            sound_seconds[matched_label] += end_time - start_time

    dominant_sound = None
    if any(sound_seconds.values()):
        best = max(sound_seconds, key=sound_seconds.get)
        if sound_seconds[best] > 0:
            dominant_sound = best

    return SoundResult(dominant_sound=dominant_sound, sound_seconds=sound_seconds, segments=segments)

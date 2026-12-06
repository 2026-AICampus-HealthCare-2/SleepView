# 수면 분석 (YOLO + HuggingFace)

웹캠 영상에서 수면 자세·뒤척임(YOLO)과 소리(코골이/이갈이/잠꼬대, HuggingFace)를 분석하는 코드입니다.
Java 웹앱(SleepView)과는 별개의 파이썬 프로젝트입니다. Eclipse가 아니라 Jupyter Notebook에서 실행합니다.

## 1. 설치

### 1) 파이썬 준비
Anaconda가 설치되어 있어야 합니다. (Anaconda Prompt에서 실행)

```bash
cd analysis
pip install -r requirements.txt
```

### 2) ffmpeg 설치 (영상에서 소리 추출할 때 필요, 파이썬 패키지 아님)

```bash
winget install --id Gyan.FFmpeg -e
```

설치 후 **Anaconda Prompt와 Jupyter를 완전히 껐다가 새로 켜야** 인식됩니다.

## 2. 실행 (Jupyter Notebook)

```bash
cd analysis
jupyter notebook
```

브라우저가 열리면 새 노트북을 만들고 아래처럼 실행합니다.

```python
from sleep_analyzer import analyze_sleep_video

result = analyze_sleep_video("test.mp4")  # 오디오 트랙 포함된 녹화 영상
result
```

결과 예시:

```python
{
  "tossCount": 2,                # 뒤척임 횟수
  "dominantPosture": "천장 보기",   # 가장 많이 취한 자세
  "postureRatio": {...},
  "soundType": "talking",        # 코골이/이갈이/잠꼬대 중 지배적인 것 (없으면 None)
  "soundSeconds": {...},
  "totalSleepMinutes": 1
}
```

테스트용 영상(`test.mp4` 등)은 각자 웹캠/카메라 앱으로 녹화해서 이 폴더에 넣고 쓰면 됩니다.
개인 영상이라 저장소에는 올리지 않았습니다 (`.gitignore` 참고).

## 3. 파일 설명

| 파일 | 역할 |
|---|---|
| `posture_analyzer.py` | YOLOv8-pose로 관절 좌표 추출 → 자세 4종 분류(천장 보기/옆으로 눕기/새우잠/엎드리기) + 뒤척임 카운트 |
| `sound_analyzer.py` | HuggingFace 오디오 분류 모델로 5초 단위 소리 분류 → 코골이/이갈이/잠꼬대 매핑 |
| `sleep_analyzer.py` | 위 둘을 합쳐 영상 하나로 전체 분석 실행 (CLI로도 실행 가능: `python sleep_analyzer.py test.mp4`) |
| `extract_frames.py` | 녹화 영상에서 프레임 이미지를 뽑아냄 (자세 학습용 데이터 준비할 때 사용) |
| `train_posture_classifier.py` | 라벨링된 자세 데이터셋으로 YOLO 분류 모델을 직접 학습 |
| `prepare_roboflow_dataset.py` | Roboflow "Folder Structure" 형식(분류용)으로 받은 데이터를 `dataset/train,val/<class>`로 재정리 |
| `merge_bbox_dataset.py` | Roboflow "YOLOv8"(Object Detection) 형식으로 받은 데이터의 바운딩박스를 잘라내 `dataset/train,val/<class>`에 합침 |
| `server.py` | Java 백엔드가 HTTP로 호출할 수 있는 FastAPI 서버 (`POST /analyze`) |

## 4. 실험 기록: 공개 데이터셋으로 학습해본 결과

Roboflow Universe의 공개 데이터셋 2개를 합쳐서 (`sleep-poses` 137장 + `sleep-posture-detection`에서 바운딩박스만 잘라낸 것) 총 849장(train)/97장(val)으로 학습을 시도했습니다.

| | v1 (137장) | v2 (849장, 데이터 합침) |
|---|---|---|
| 검증 정확도(top1) | 82.7% | 84.5% |
| 우리 테스트 영상(`test.mp4`)에서의 실제 분류 | 옆으로 눕기로 오판 | 옆으로 눕기로 오판 (거의 동일) |

**결론: 공개 데이터로 학습한 모델은 검증 정확도는 괜찮게 나오지만, 우리 실제 웹캠 각도/조명에서는 거의 통하지 않았습니다.** 데이터를 늘려도 개선되지 않은 걸 보면, 문제는 데이터 양이 아니라 **공개 데이터의 촬영 환경(각도/조명/배경)이 우리 서비스 환경과 다르기 때문**으로 보입니다.

재현 방법:
```bash
# 1) Roboflow에서 "Folder Structure" 형식으로 받은 sleep-poses 데이터 정리
python prepare_roboflow_dataset.py roboflow_raw dataset

# 2) Roboflow에서 "YOLOv8" 형식으로 받은 sleep-posture-detection 데이터를 잘라서 합침
python merge_bbox_dataset.py roboflow_bbox_raw dataset

# 3) 학습
python train_posture_classifier.py dataset --epochs 50
```

**다음 단계로 반드시 필요한 것**: [DATA_COLLECTION.md](DATA_COLLECTION.md) 가이드대로 팀원들이 실제 서비스 환경(우리 카메라 각도, 수면등 조명)에서 직접 찍은 사진을 `dataset/train/<class>`, `dataset/val/<class>`에 추가해서 재학습해야 실사용 가능한 정확도가 나올 것으로 보입니다.

## 5. 현재 한계 (중요)

- **자세 분류는 기본값이 규칙 기반(관절 각도/거리 휴리스틱)입니다.** 공개 데이터로 학습시켜본 모델(`classifier_weights` 옵션)도 있지만, 위 실험 기록에서 보듯 아직 실사용 정확도가 규칙 기반보다 낫다고 보기 어려워 기본값으로 쓰지 않습니다. 실사용 가능한 모델을 만들려면 우리 환경에서 직접 찍은 데이터가 필요합니다:
  1. 다양한 자세로 녹화 (우리 서비스와 같은 카메라 각도/조명)
  2. `extract_frames.py`로 프레임 추출
  3. `face_up` / `side` / `fetal` / `prone` 4개 폴더로 수동 분류 → `dataset/train/<class>`, `dataset/val/<class>`에 추가 (기존 공개 데이터와 합쳐짐)
  4. `train_posture_classifier.py dataset`으로 재학습 → `best.pt` 생성
  5. `analyze_video(..., classifier_weights="best.pt")`로 교체 후 실제 영상으로 검증
- **소리 분류는 범용 AudioSet 모델을 키워드로 매핑한 것**이라 특히 "이갈이" 인식 정확도가 낮을 수 있습니다. 정확도가 중요하면 직접 라벨링한 데이터로 파인튜닝 필요.
- 웹(브라우저)에서 녹화한 영상을 이 파이프라인으로 자동으로 넘기는 연동은 아직 안 되어 있습니다 (현재는 파일을 수동으로 넣고 노트북에서 실행).

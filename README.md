# SleepView (슬립뷰)

웨어러블 없이, 웹캠 하나로 완성하는 비접촉 AI 수면 코칭 웹 서비스

## 📌 팀원

| 이름 | 역할 |
|---|---|
| 장유정 (팀장) | PM, Front-end — JSP/JSTL 화면 설계 및 UI 구현, Back-end 보조 |
| 유재홍 | Back-end — Spring MVC 서버, 분석 서버 연동, 발표 |
| 김정우 | AI / Computer Vision — 자세 분류·소리 분석 모델 개발 |
| 김민정 | DB — 데이터베이스 설계 및 구축 |

## 📌 프로젝트 소개

SleepView는 스마트워치 같은 웨어러블 기기 없이, **웹캠 영상 하나만으로** 수면 중 자세·뒤척임·소리(코골이·이갈이·잠꼬대)를 분석하고, 그 결과를 AI가 사람이 읽기 쉬운 문장으로 설명해 주는 웹 서비스입니다.

회원가입 시 짧은 설문으로 초기 수면 성향을 진단하고, 이후 웹캠으로 녹화한 하룻밤의 데이터가 쌓이면서 일별 리포트와 월간 캘린더로 수면 습관을 추적할 수 있습니다.

## 🎯 프로젝트 목적

스마트워치·수면 앱 같은 기존 수면 기술은 매일 착용해야 하고 측정 정확도·검증 수준에도 한계가 있어, 정작 힘든 밤일수록 쓰지 않게 되는 문제가 있습니다.

SleepView는 이미 대부분의 사람이 가지고 있는 노트북·웹캠만으로 추가 구매 없이 바로 시작할 수 있는 수면 관리 서비스를 만드는 것을 목표로 개발했습니다.

## ✨ 주요 기능

### 1. 🛏️ 온보딩 수면 진단
회원가입 직후 4문항 설문(수면 난이도·아침 만족도·일상 영향도·잠을 설치는 원인)으로 초기 수면 성향을 진단하고 `onboard_surveys`에 점수·응답을 저장합니다.

### 2. 📷 웹캠 수면 분석
브라우저에서 `MediaRecorder API`로 녹화한 영상을 녹화 종료 시점에 통째로 서버에 업로드합니다. Spring이 이 영상을 Python 분석 서버(FastAPI)에 그대로 전달해 자세·뒤척임·소리를 분석합니다.

### 3. 🌙 AI 수면 코멘트
분석 결과(뒤척임 횟수, 주요 자세, 감지된 소리, 수면 시간)를 OpenAI Chat Completions API(`gpt-4o-mini`)에 전달해, 2~3문장의 다정한 설명과 조언으로 요약합니다.

### 4. 📅 일별 리포트 & 수면 캘린더
날짜별 수면 데이터를 카드로 확인하고, 월간 캘린더에서는 수면 점수를 좋음/보통/나쁨 색상으로 표시해 한눈에 추이를 파악할 수 있습니다.

### 5. ▶️ 추천 콘텐츠
명상·백색소음·스트레칭 등 카테고리별 수면 도움 영상을 제공하며, 홈 화면에는 매번 다른 콘텐츠가 무작위로 노출됩니다.

### 6. 👤 마이페이지
이메일·비밀번호 변경, 목표 취침/기상 시간 설정 등 계정 정보를 관리합니다. 목표 취침/기상 시간은 수면 점수 계산의 기준값으로도 쓰입니다.

## 🏗️ 시스템 구조

```
┌──────────────────────┐
│   브라우저 (웹캠 녹화)    │
│  MediaRecorder API    │
└──────────┬────────────┘
           │ POST /webcam/analysis-complete (video)
           ▼
┌──────────────────────┐
│     Spring MVC        │
│  WebcamController /   │
│  DAO / OpenAiService   │
└───────┬───────┬───────┘
        │       │
        │       │ POST /analyze (video bytes)
        │       ▼
        │ ┌────────────────────┐
        │ │  Python FastAPI     │
        │ │  (analysis/server)  │
        │ │  YOLOv8-Pose + 분류기│
        │ │  librosa + 오디오모델 │
        │ └────────────────────┘
        ▼
┌───────────────┐
│     MySQL      │
│ users / sleep_ │
│ sessions 등    │
└───────────────┘
```

### AI 분석 처리 흐름
```
웹캠 영상 녹화 종료
    ↓
Spring (/webcam/analysis-complete)
    ↓
FastAPI (/analyze) 로 영상 원본 전달
    ↓
ffmpeg 재인코딩 → YOLOv8-Pose 관절 좌표 추출 → 자세 분류
    ↓
오디오 트랙 추출 → 5초 단위 소리 이벤트 분류 (코골이/이갈이/잠꼬대)
    ↓
{ tossCount, dominantPosture, soundType, totalSleepMinutes } JSON 응답
    ↓
Spring이 목표 수면시간 대비 수면 점수(SleepScoreUtil) 계산
    ↓
OpenAiService가 AI 코멘트 생성 → sleep_sessions 저장
    ↓
JSP 화면에 결과 표시
```

## 🗄️ 데이터베이스 구조

| 테이블 | 설명 |
|---|---|
| `users` | 사용자 계정, 목표 취침/기상 시간 |
| `onboard_surveys` | 온보딩 설문 응답 및 초기 수면 점수 |
| `sleep_sessions` | 웹캠 분석으로 생성된 하룻밤 수면 기록(자세/뒤척임/소리/점수) |
| `contents` | 명상·백색소음·스트레칭 추천 콘텐츠 |
| `recommended_contents` | 사용자에게 추천/노출된 콘텐츠 이력 및 북마크 |
| `chat_scripts` | AI 챗봇 대화 스크립트(질문/선택지) |
| `chat_responses` | 사용자의 챗봇 응답 기록 |

### 주요 관계
```
users
 ├── 1:N ── onboard_surveys
 ├── 1:N ── sleep_sessions
 ├── 1:N ── chat_responses
 └── 1:N ── recommended_contents

contents
 └── 1:N ── recommended_contents

chat_scripts
 └── 1:N ── chat_responses
```

## 🛠️ 기술 스택

**Frontend**
- HTML5 / CSS3 / JavaScript
- JSP / JSTL

**Backend**
- Java 11
- Spring MVC 5.3 (Spring JDBC, `JdbcTemplate`)
- jBCrypt (비밀번호 해싱)
- Jasypt (설정값 암호화)
- Jackson (JSON 파싱)

**AI 분석 서버**
- Python / FastAPI
- Ultralytics YOLOv8-Pose + 커스텀 자세 분류기
- librosa + HuggingFace 오디오 분류 모델
- ffmpeg (영상 재인코딩, 오디오 추출)

**LLM**
- OpenAI Chat Completions API (`gpt-4o-mini`)

**Database**
- MySQL 8

**Development**
- Eclipse, Maven, Apache Tomcat 9

## 🔄 주요 서비스 흐름

**회원가입 & 온보딩 (최초 1회)**
```
랜딩(로그인/회원가입)
   ↓
온보딩 수면 설문 (4문항)
   ↓
초기 수면 성향 진단 결과 저장
   ↓
홈 대시보드 진입
```

**웹캠 수면 분석 (매일 밤)**
```
홈 대시보드
   ↓
웹캠 녹화 시작 → 종료
   ↓
분석 서버(FastAPI) 호출
   ↓
자세 · 뒤척임 · 소리 분석
   ↓
수면 점수 계산 + AI 코멘트 생성
   ↓
sleep_sessions 저장
```

**리포트 확인 (다음날 아침)**
```
홈 대시보드
   ↓
일별 리포트 카드 확인
   ↓
월간 캘린더에서 색상으로 추이 파악
   ↓
필요 시 추천 콘텐츠로 개선 유도
```

로그인 세션이 없으면 모든 화면은 랜딩(`/main`)으로 리다이렉트됩니다. 웹캠 녹화는 실시간 스트리밍이 아니라, 종료 버튼을 누른 시점에 전체 영상을 한 번에 분석 서버로 전송하는 방식입니다.

## 🔧 주요 트러블슈팅

### 1. webm 영상의 fps 메타데이터 오류
**문제**: 브라우저 `MediaRecorder`가 만든 webm 파일은 길이/fps 메타데이터가 없어, OpenCV가 fps를 실제와 다르게(예: 1000fps) 읽어 프레임 분석이 어긋났습니다.

**해결**: 분석 전 ffmpeg로 mp4로 재인코딩해 정상적인 메타데이터를 확보하는 전처리 단계(`normalize_video`)를 추가했습니다.

### 2. 회원 탈퇴 시 외래키 제약 오류
**문제**: `sleep_sessions` 등 자식 테이블이 `users`를 참조하고 있어, 회원만 바로 삭제하면 무결성 오류가 발생했습니다.

**해결**: `recommended_contents → chat_responses → sleep_sessions → onboard_surveys → users` 순서로 자식 데이터를 먼저 정리한 뒤 회원을 삭제하도록 `UserDao`에 구현했습니다.

### 3. 수면 소리 학습 데이터 부족
**문제**: 코골이·잠꼬대 등 직접 녹음한 원본 샘플이 적어 분류기 학습이 어려웠습니다.

**해결**: 피치·속도·노이즈·음량을 변형하는 오디오 증강으로 원본당 여러 변형을 생성해 데이터를 확보했습니다.

## ⚠️ 현재 한계

- 자세 분류는 공개 데이터셋으로 학습한 모델이 실제 서비스 촬영 환경(카메라 각도·조명)에서는 아직 충분히 정확하지 않아, 팀 자체 촬영 데이터로 추가 학습이 필요합니다. (자세한 실험 기록은 [`analysis/README.md`](analysis/README.md) 참고)
- 소리 분류는 범용 오디오 분류 모델을 키워드로 매핑한 방식이라, 특히 이갈이 인식 정확도가 낮을 수 있습니다.
- 웹캠 녹화는 실시간 스트리밍이 아닌 사후 업로드 방식이라, 분석 결과를 확인하기까지 다소 시간이 걸립니다.

## 📈 향후 발전 방향

1. **팀 자체 데이터 재학습** — 실제 서비스 환경(카메라 각도·조명)에서 촬영한 데이터로 자세 분류기를 재학습해 정확도 개선
2. **실시간/근실시간 분석** — 녹화 종료 후 일괄 분석이 아닌, 야간 중 주기적 분석으로 전환
3. **B2B 확장** — 실버타운·기숙사 등 단체 생활 시설을 위한 수면 모니터링 솔루션
4. **의료 연계** — 장기 축적된 수면 데이터를 병원 방문 전 사전 스크리닝 자료로 제공

## 📂 프로젝트 구조

```
SleepView
├── src
│   └── main
│       ├── java
│       │   └── com.sleepview
│       │       ├── controller   # Chat, Home, Landing, Login, MyPage, Onboarding,
│       │       │                # Page, Recommendation, Report, Signup, Webcam
│       │       ├── dao          # Chat, Content, Home, User (JdbcTemplate)
│       │       ├── dto
│       │       ├── service      # ContentService, OpenAiService
│       │       └── util         # CalendarUtil, EncryptTool, PasswordUtil, SleepScoreUtil
│       │
│       ├── resources
│       │   ├── db.properties      # DB 접속 정보 (비밀번호는 ENC(...) 암호화)
│       │   └── openai.properties  # OpenAI API 키 (ENC(...) 암호화)
│       │
│       └── webapp
│           ├── WEB-INF
│           │   ├── spring         # root-context.xml, servlet-context.xml
│           │   └── views          # home, landing, mypage, onboarding,
│           │                      # recommendations, records, report, videoAnalysis
│           └── resources          # css, js
│
├── analysis                # 별도의 Python 분석 프로젝트 (YOLO/오디오 모델 학습 + FastAPI 서버)
│   ├── posture_analyzer.py
│   ├── sound_analyzer.py
│   ├── sleep_analyzer.py
│   ├── server.py           # FastAPI 서버 (POST /analyze)
│   └── README.md           # 분석 서버 설치/실행/실험 기록
│
└── pom.xml
```

## 🔐 환경변수 및 보안

`db.properties`, `openai.properties`의 민감한 값은 평문이 아니라 [Jasypt](http://www.jasypt.org/)로 암호화한 `ENC(...)` 형태로만 커밋합니다.

```properties
jdbc.password=ENC(암호화된값)
openai.api.key=ENC(암호화된값)
```

복호화에 필요한 마스터 비밀번호는 코드/저장소 어디에도 두지 않고, 실행 시 `JASYPT_PASSWORD` 환경변수로만 전달합니다 (`root-context.xml`의 `passwordEnvName` 설정).

새 값을 암호화하려면 `EncryptTool`을 직접 실행합니다.

```bash
java -cp "<jasypt jar 경로>;target/classes" com.sleepview.util.EncryptTool <마스터비밀번호> <암호화할값>
```

콘솔에 출력된 `ENC(...)` 값을 properties 파일에 그대로 붙여넣으면 됩니다. **마스터 비밀번호와 API 키 원문은 커밋·채팅·이슈 등 어디에도 남기지 않습니다.**

## 👥 프로젝트

- **Project**: SleepView (슬립뷰)
- **Type**: 비접촉 AI 수면 코칭 웹 서비스
- **Development**: Spring MVC + JSP + MySQL + Python FastAPI
- **AI Server**: YOLOv8-Pose + 오디오 분류 모델 기반 FastAPI

## 📌 핵심 기능 요약

```
🛏️ 온보딩 수면 설문
       ↓
📷 웹캠 수면 녹화
       ↓
🤖 YOLOv8 자세 분석 + 오디오 소리 분석
       ↓
🌙 AI 수면 코멘트 생성
       ↓
📅 일별 리포트 · 월간 캘린더
       ↓
▶️ 추천 콘텐츠로 개선 유도
```

SleepView는 수면 데이터를 단순히 기록하는 것을 넘어, 웨어러블 없이도 누구나 자신의 수면을 객관적으로 이해하고 꾸준히 관리할 수 있도록 만든 프로젝트입니다.


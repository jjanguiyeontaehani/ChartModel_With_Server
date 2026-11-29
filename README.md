# 미션 주제

### Decoder-only Transformer 기반 주가 예측 모델과 사용자 요청 주가 실시간 예측 웹 구현 챌린지

# 도전 목표

1. PyTorch를 활용한 Decoder-only Transformer 기반 매 시간의 종가 예측 모델 개발
2. Django 웹 프레임워크를 사용한 사용자 요청 주식 학습 및 실시간 예측 웹 애플리케이션 구축


# 기술 스택
### 모델 개발 및 데이터 처리
- Python
- PyTorch
- Pandas
- Numpy
### 웹 애플리케이션 개발
- Django


# 프로젝트 구조
- [X] model: Decoder-only Transformer 모델
    - [X] config: 각종 설정 파일
    - [X] pretrained: 사전 학습된 모델 가중치
    - [X] transformer.py: Transformer 모델 구현
    - [X] train.py: 모델 학습 스크립트
    - [X] predict.py: 모델 예측 스크립트 (최신 window로 미래 종가 예측)
    - [X] evaluate.py: 시간순 분할, 기준선(persistence/drift), offset별 지표, JSONL 로그
    - [X] checkpoint.py: 가중치 + config + 피처 목록 + 스케일러를 함께 저장/로드
- [X] data: 주가 데이터셋 및 전처리 스크립트
    - [X] raw: 원본 주가 데이터
    - [X] processed: 전처리된 주가 데이터
    - [X] features.py: 학습/평가/예측/웹앱 공용 전처리 (지표, 피처, 타깃, 스케일러)
    - [X] preprocess.py: 데이터 전처리 스크립트
    - [X] fetch_data.py: 주가 데이터 수집 스크립트
- [ ] web_app: Django 웹 애플리케이션
    - [ ] domain: 비즈니스 로직 앱
        - [ ] services.py: 비즈니스 로직 서비스
            - [X] add_technical_indicators(): 기술적 지표 추가 함수
            - [X] predict_price(): 실시간 종가 예측 함수
    - [ ] services: 공통 서비스 앱
        - [ ] controllers.py: 컨트롤러 로직
            - [X] train_model(): 모델 학습 함수
            - [ ] schedule_model_update(): 모델 업데이트 스케줄링 함수
            - [ ] handle_user_request(): 사용자 요청 처리 함수
            - [ ] send_response(): 응답 전송 함수
        - [ ] tasks.py: 주기적 작업 정의
            - [X] update_models(): 매 시간 모델 업데이트 작업
            - [X] train_on_request(): 사용자 요청 시 모델 학습 작업
    - [ ] view: 메인 페이지 앱
        - [ ] templates: HTML 템플릿
            - [ ] index.html: 메인 페이지 템플릿
        - [X] views.py: 뷰 로직
        - [ ] urls.py: URL 라우팅
    - [ ] repositories: 주가 요청 처리 백엔드 앱
        - [ ] models.py: 데이터베이스
            - [X] modelStatus: 모델 상태 저장
            - [X] stock: 주가 모델 목록
            - [X] stockData: 주가 데이터 저장
            - [ ] celery: Celery 작업 관리
- [ ] requirements.txt: 프로젝트 의존성 목록
- [ ] README.md: 프로젝트 설명 문서
- main.py: 프로젝트 진입점


# 데이터 파이프라인 (입력 / 타깃)
- **공용 전처리**: 학습, 평가, 예측, 웹앱 모두 `data/features.py`의 `build_feature_frame()`을 거칩니다. 입력 DataFrame의 열 이름(대소문자)이나 순서, high/low·지표 열 포함 여부와 무관하게 출력 열 순서는 항상 `ModelConfig.feature_cols`입니다.
- **정상(stationary) 입력**: 원 가격 대신 로그 수익률과 비율 피처를 씁니다. 예: `log(close/prev_close)`, `open/close-1`, `sma_k/close-1`, `band/close-1`, `bollinger_width/close`, `rsi/100-0.5`, `macd/close`, 로그 거래량 rolling z-score. 피처 목록은 `ModelConfig.feature_cols`에서 바꿀 수 있습니다.
- **warm-up 처리**: 지표는 OHLCV에서 다시 계산하고, 앞쪽 warm-up 행(기본 49개, `sma_50` 기준)은 bfill하지 않고 버립니다. 버린 뒤에 train/val/test를 시간순으로 나눕니다.
- **스케일러**: 피처별 z-score를 train 구간 행에만 맞춥니다(모든 학습 종목을 합친 전역 스케일러). val/test 통계는 쓰지 않습니다.
- **타깃**: offset k(1..max(future_offset))마다 `log(close_{t+k}/close_t)`를 train 구간의 horizon별 표준편차로 나눈 값입니다. 평균은 빼지 않으므로 0이 곧 "변화 없음(persistence)"입니다. 출력층은 exp/clamp 없는 선형층이고, 평가 지표는 가격 비율 `exp(out*std)`로 되돌려 계산합니다.
- **체크포인트**: `model/checkpoint.py`가 가중치, config, 피처 목록, 스케일러를 한 파일에 저장합니다. 이전 형식(state_dict만 있는 `.pth`)은 명확한 오류와 함께 거부되므로 다시 학습해야 합니다.
- **테스트**: `tests/`는 합성 데이터와 CPU만 씁니다(실데이터 학습 없음).

# 기본 서비스
1. 사용자가 요청한 주식 종목에 대해 모델 학습 후 UI에 실시간 예측 결과 제공
2. 매 1시간마다 종가 예측 모델 업데이트

# 비즈니스 로직
### 종목 학습 및 예측 플로우
1. 사용자가 웹 애플리케이션을 통해 주식 종목을 입력
2. 입력된 종목에 대해 데이터 수집 및 전처리 수행
3. Decoder-only Transformer 모델을 사용하여 종가 예측 모델 학습
4. 학습된 모델정보 및 주식 데이터를 데이터베이스에 저장
5. 초기 학습 완료 시 및 1시간마다 모델을 사용하여 실시간 종가 예측 수행


# 설치 및 실행 방법
아직 프로젝트를 전부 완성하지는 못했지만, 아래의 명령어로 필요한 패키지및 구현된 기능들을 설치하고 실행할 수 있습니다.

### 패키지 설치
```bash
uv uv sync
```

### 모델 학습
```bash
cd web_app
python manage.py shell

from services.tasks import train_on_request

train_on_request('AAPL') # 'AAPL'을 원하는 주식 심볼로 변경 가능
```

### 웹 애플리케이션 실행
```bash
uv uv sync

cd web_app
python manage.py runserver
```

# 향후 계획
1. 모델 학습 및 예측 기능 완성
    - 모델 학습 및 예측 기능이 서브 프로세스로 완전히 분리되도록 개선
2. Django 웹 애플리케이션과의 통합
3. 테스트 케이스 작성
4. 프로젝트 리팩터링 및 최적화
5. 배포 자동화 스크립트 작성
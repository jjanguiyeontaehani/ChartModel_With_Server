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
    - [X] features.py: 학습/평가/예측/웹앱 공용 전처리 (지표, 피처, 타깃, 스케일러, 필요 이력 bar 수)
    - [X] trading_calendar.py: 미국 주식 정규장 캘린더 (주말/NYSE 휴장일/조기 폐장, 다음 1h bar 시각)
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
            - [X] update_models(): 매 시간 전 종목 예측 갱신 (종목별 실패 격리)
            - [X] predict_for_symbol(): 한 종목 예측 갱신 작업
            - [X] train_on_request(): 사용자 요청 시 모델 학습 후 predict_for_symbol 비동기 호출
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

# 서빙 경로 (예측 저장 / Celery)
- **예측 행 스키마** (`repositories.models.StockData`): 실제 bar와 예측 bar를 같은 테이블에 `(stock, time)` 유일 키로 저장합니다. 예측 행은 `is_predicted=True`, `close`(예측 종가), `open`(예측 시작 시점의 마지막 실제 종가), `horizon`(k번째 미래 bar), `model_version`(`파일명@수정시각`), `created_at`을 갖고 `high/low/volume`은 NULL입니다.
- **교체 규칙** (`services.controller.save_stock_data_to_db`): 새 예측은 그 종목의 이전 예측 행을 모두 지우고 다시 씁니다(중복 없음). 같은 시각에 실제 bar가 들어오면 실제 bar가 예측을 덮어쓰고, 예측은 실제 bar를 덮어쓰지 않습니다.
- **예측 시각**: offset k는 "k번째 미래 거래 bar"입니다. `data/trading_calendar.py`가 주말, NYSE 휴장일(규칙 기반 + 임시 휴장 목록), 13:00 조기 폐장을 반영해 시각을 만듭니다. yfinance 1h bar(09:30, 10:30, ... ET 시작, UTC)를 웹앱이 정시로 내림하므로 라벨은 09:00~15:00 ET입니다. 목록에 없는 임시 휴장, 장전/장후 거래는 반영하지 않습니다.
- **조회/보관 bar 수**: 예측 입력은 실제 bar만 최신 `required_history_bars(체크포인트 config)` = warm-up(49) + `window_size` + 여유 50개를 읽습니다. DB는 종목마다 실제 bar를 `max(차트 표시 300, required_history_bars)`개 남기고, 예측 행은 이 개수에 넣지 않습니다.
- **모델 파일 선택**: `web_app/model/trained/{SYMBOL}_model.pth` 또는 `{SYMBOL}_model_<태그>.pth`만 정확히 매칭하고(GOOG가 GOOGL 파일을 잡지 않음), 그중 수정 시각이 가장 최신인 파일을 씁니다. 파일이 없으면 경고 후 건너뜁니다.
- **Celery 구성**: `update_models`는 종목별 `try/except`로 실패를 기록하고 다음 종목을 계속 처리하며 종목별 결과 dict를 반환합니다. `train_on_request`는 학습 후 학습한 종목만 `predict_for_symbol.delay(symbol)`로 별도 작업에 넘깁니다(학습 작업 안에서 전 종목 예측을 동기 실행하지 않음).
- **DB 파일**: `web_app/db.sqlite3`는 git에서 추적하지 않습니다. 새로 받은 뒤 `python manage.py migrate`로 만듭니다. 기존 `web_app/model/trained/*.pth`(이전 v1 형식)는 현재 로더가 거부하므로 다시 학습해야 합니다.
- **테스트**: `cd web_app && python manage.py test` (임시 in-memory DB, 네트워크·학습 없음, 무작위 가중치의 작은 체크포인트 사용).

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